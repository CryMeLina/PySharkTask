from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.sql.functions import col, lit, when
import pytest

def get_products_with_categories(products_df: DataFrame, 
                               categories_df: DataFrame, 
                               product_category_links_df: DataFrame) -> DataFrame:
    """
    Делаем датафрейм где будут все продукты и их категории, 
    а еще продукты без категорий тоже покажем
    
    Аргументы:
        products_df: датафрейм с продуктами, нужны колонки ['product_id', 'product_name']
        categories_df: датафрейм с категориями, нужны колонки ['category_id', 'category_name']
        product_category_links_df: датафрейм связей, нужны колонки ['product_id', 'category_id']
    
    Возвращает:
        Датафрейм с колонками ['product_name', 'category_name'] - тут все что надо
    """
    
    # Сначала проверяем что все нужные колонки есть чтобы не упасть потом
    required_product_cols = ['product_id', 'product_name']
    required_category_cols = ['category_id', 'category_name']
    required_link_cols = ['product_id', 'category_id']
    
    # Проверяем продукты
    for col_name in required_product_cols:
        if col_name not in products_df.columns:
            raise ValueError(f"В products_df нет колонки {col_name}!")
    
    # Проверяем категории
    for col_name in required_category_cols:
        if col_name not in categories_df.columns:
            raise ValueError(f"В categories_df нет колонки {col_name}!")
    
    # Проверяем связи
    for col_name in required_link_cols:
        if col_name not in product_category_links_df.columns:
            raise ValueError(f"В product_category_links_df нет колонки {col_name}!")
    
    # Делаем джойн чтобы получить пары продукт-категория
    # Берем связи, присоединяем продукты и категории
    product_category_pairs = (
        product_category_links_df
        .join(products_df, "product_id", "inner")  # inner - берем только те что есть в обеих таблицах
        .join(categories_df, "category_id", "inner")
        .select("product_name", "category_name")  # берем только то что нужно
    )
    
    # Теперь находим продукты у которых нет категорий
    # left_anti - берем только те продукты которых нет в связях
    products_without_categories = (
        products_df
        .join(product_category_links_df, "product_id", "left_anti")  # крутая штука - показывает что есть только слева
        .select(
            col("product_name"), 
            lit(None).cast(StringType()).alias("category_name")  # делаем category_name как None
        )
    )
    
    # Теперь объединяем все вместе - и продукты с категориями и без
    result_df = product_category_pairs.union(products_without_categories)
    
    return result_df

# Тесты будем писать тут
class TestProductsWithCategories:
    
    @pytest.fixture
    def spark(self):
        """Делаем spark сессию для тестов"""
        return SparkSession.builder \
            .appName("test") \
            .master("local[2]") \
            .getOrCreate()
    
    @pytest.fixture
    def sample_data(self, spark):
        """Готовим тестовые данные чтобы проверять работу"""
        # Описываем какие колонки будут в таблицах
        products_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("product_name", StringType(), True)
        ])
        
        categories_schema = StructType([
            StructField("category_id", IntegerType(), True),
            StructField("category_name", StringType(), True)
        ])
        
        links_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("category_id", IntegerType(), True)
        ])
        
        # Данные для тестов - продукты
        products_data = [
            (1, "Laptop"),
            (2, "Smartphone"),
            (3, "Book"),
            (4, "Headphones"),
            (5, "Tablet"),
            (6, "Product Without Category")  # специально без категории
        ]
        
        # Данные для категорий
        categories_data = [
            (1, "Electronics"),
            (2, "Computers"),
            (3, "Mobile"),
            (4, "Literature"),
            (5, "Empty Category")  # категория без продуктов
        ]
        
        # Связи между продуктами и категориями
        links_data = [
            (1, 1),  # Laptop - Electronics
            (1, 2),  # Laptop - Computers (у ноута две категории)
            (2, 1),  # Smartphone - Electronics
            (2, 3),  # Smartphone - Mobile
            (3, 4),  # Book - Literature
            (4, 1),  # Headphones - Electronics
            (5, 1),  # Tablet - Electronics
            (5, 3),  # Tablet - Mobile
        ]
        
        # Создаем датафреймы из данных
        products_df = spark.createDataFrame(products_data, products_schema)
        categories_df = spark.createDataFrame(categories_data, categories_schema)
        links_df = spark.createDataFrame(links_data, links_schema)
        
        return products_df, categories_df, links_df
    
    def test_basic_functionality(self, spark, sample_data):
        """Проверяем что вообще работает и выдает то что нужно"""
        products_df, categories_df, links_df = sample_data
        
        # Вызываем нашу функцию
        result_df = get_products_with_categories(products_df, categories_df, links_df)
        result_data = sorted(result_df.collect(), key=lambda x: (x['product_name'] or '', x['category_name'] or ''))
        
        # Проверяем что количество строк правильное
        assert result_df.count() == 9  # 8 связей + 1 продукт без категории
        
        # Список того что должно быть в результате
        expected_pairs = [
            ("Book", "Literature"),
            ("Headphones", "Electronics"),
            ("Laptop", "Computers"),
            ("Laptop", "Electronics"),
            ("Product Without Category", None),  # продукт без категории
            ("Smartphone", "Electronics"),
            ("Smartphone", "Mobile"),
            ("Tablet", "Electronics"),
            ("Tablet", "Mobile")
        ]
        
        # Получаем что реально получилось
        actual_pairs = [(row['product_name'], row['category_name']) for row in result_data]
        
        # Сравниваем что должно быть и что есть
        assert sorted(actual_pairs) == sorted(expected_pairs)
    
    def test_products_without_categories(self, spark, sample_data):
        """Проверяем что продукты без категорий правильно находятся"""
        products_df, categories_df, links_df = sample_data
        
        result_df = get_products_with_categories(products_df, categories_df, links_df)
        
        # Ищем продукты у которых category_name is None
        products_without_categories = result_df.filter(col("category_name").isNull())
        # Получаем список имен таких продуктов
        products_without_categories_list = [row['product_name'] for row in products_without_categories.collect()]
        
        # Проверяем что наш продукт без категории есть в результате
        assert "Product Without Category" in products_without_categories_list
        # И что такой продукт только один
        assert products_without_categories.count() == 1
    
    def test_products_with_multiple_categories(self, spark, sample_data):
        """Проверяем продукты у которых несколько категорий"""
        products_df, categories_df, links_df = sample_data
        
        result_df = get_products_with_categories(products_df, categories_df, links_df)
        
        # Смотрим на ноут - у него должно быть 2 категории
        laptop_categories = result_df.filter(col("product_name") == "Laptop")
        assert laptop_categories.count() == 2  # проверяем что действительно 2
        
        # Проверяем какие именно категории у ноута
        laptop_category_names = [row['category_name'] for row in laptop_categories.collect()]
        assert "Electronics" in laptop_category_names
        assert "Computers" in laptop_category_names
    
    def test_empty_links(self, spark):
        """Проверяем что будет если нет связей вообще"""
        # Создаем схемы
        products_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("product_name", StringType(), True)
        ])
        
        categories_schema = StructType([
            StructField("category_id", IntegerType(), True),
            StructField("category_name", StringType(), True)
        ])
        
        links_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("category_id", IntegerType(), True)
        ])
        
        # Данные - продукты есть, категории есть, но связей нет
        products_data = [
            (1, "Product 1"),
            (2, "Product 2")
        ]
        
        categories_data = [
            (1, "Category 1"),
            (2, "Category 2")
        ]
        
        links_data = []  # пустой список связей
        
        # Создаем датафреймы
        products_df = spark.createDataFrame(products_data, products_schema)
        categories_df = spark.createDataFrame(categories_data, categories_schema)
        links_df = spark.createDataFrame(links_data, links_schema)
        
        # Запускаем нашу функцию
        result_df = get_products_with_categories(products_df, categories_df, links_df)
        
        # Должны получить оба продукта без категорий
        assert result_df.count() == 2
        assert result_df.filter(col("category_name").isNull()).count() == 2
    
    def test_empty_categories(self, spark):
        """Проверяем случай когда категорий вообще нет"""
        products_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("product_name", StringType(), True)
        ])
        
        categories_schema = StructType([
            StructField("category_id", IntegerType(), True),
            StructField("category_name", StringType(), True)
        ])
        
        links_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("category_id", IntegerType(), True)
        ])
        
        products_data = [
            (1, "Product 1"),
            (2, "Product 2")
        ]
        
        categories_data = []  # нет категорий вообще
        links_data = [
            (1, 1),  # ссылка на категорию которой нет
        ]
        
        products_df = spark.createDataFrame(products_data, products_schema)
        categories_df = spark.createDataFrame(categories_data, categories_schema)
        links_df = spark.createDataFrame(links_data, links_schema)
        
        result_df = get_products_with_categories(products_df, categories_df, links_df)
        
        # Все продукты должны быть без категорий потому что категорий нет
        assert result_df.count() == 2
        assert result_df.filter(col("category_name").isNull()).count() == 2
    
    def test_missing_columns(self, spark, sample_data):
        """Проверяем что будет ошибка если нет нужных колонок"""
        products_df, categories_df, links_df = sample_data
        
        # Удаляем колонку product_name чтобы проверить валидацию
        products_df_wrong = products_df.drop("product_name")
        
        # Должна быть ошибка
        with pytest.raises(ValueError, match="В products_df нет колонки product_name!"):
            get_products_with_categories(products_df_wrong, categories_df, links_df)

# Пример как использовать эту функцию
def example_usage():
    """Показываем как использовать нашу функцию на примере"""
    spark = SparkSession.builder \
        .appName("ProductsWithCategories") \
        .master("local[2]") \
        .getOrCreate()
    
    # Делаем тестовые данные
    products_data = [
        (1, "iPhone 15"),
        (2, "MacBook Pro"),
        (3, "Python Programming Book"),
        (4, "Wireless Earbuds"),
        (5, "Product Without Cats")  # продукт без категорий
    ]
    
    categories_data = [
        (1, "Mobile Phones"),
        (2, "Laptops"),
        (3, "Books"),
        (4, "Accessories")
    ]
    
    links_data = [
        (1, 1),  # iPhone - Mobile Phones
        (2, 2),  # MacBook - Laptops
        (2, 4),  # MacBook - Accessories (две категории)
        (3, 3),  # Book - Books
        (4, 4),  # Earbuds - Accessories
    ]
    
    # Создаем датафреймы
    products_df = spark.createDataFrame(products_data, ["product_id", "product_name"])
    categories_df = spark.createDataFrame(categories_data, ["category_id", "category_name"])
    links_df = spark.createDataFrame(links_data, ["product_id", "category_id"])
    
    # Используем нашу функцию
    result_df = get_products_with_categories(products_df, categories_df, links_df)
    
    print("Результат работы функции:")
    result_df.show()  # показываем что получилось
    
    # Можно сохранить если нужно
    # result_df.write.mode("overwrite").parquet("output/products_with_categories")
    
    spark.stop()

if __name__ == "__main__":
    # Запускаем пример
    example_usage()