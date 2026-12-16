"""One place to build the SparkSession, so every pipeline runs with the same settings."""
import os

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def get_spark(app_name: str) -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        # local[*] = driver and executor share one JVM, one task slot per CPU thread.
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        # Must be set before the JVM starts. In local mode this is all of Spark's heap.
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "10g"))
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        # Default is 200 shuffle partitions, too many for one laptop.
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "64"))
        # Same results whatever time zone the machine is in.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    # Adds the Delta jar matching the installed package (downloaded on first run).
    return configure_spark_with_delta_pip(builder).getOrCreate()
