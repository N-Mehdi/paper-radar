"""Local Spark session with S3 (s3a) and the PostgreSQL JDBC driver."""

from __future__ import annotations

from pyspark.sql import SparkSession

from paper_radar.config import Settings

# hadoop-aws must match the Hadoop version bundled with pyspark (3.5.0 for 4.2.1).
SPARK_PACKAGES = (
    "org.apache.hadoop:hadoop-aws:3.5.0",
    "org.postgresql:postgresql:42.7.15",
)


def build_spark(settings: Settings, app_name: str, driver_memory: str = "12g") -> SparkSession:
    ssl = "true" if settings.s3_endpoint_url.startswith("https://") else "false"
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.jars.packages", ",".join(SPARK_PACKAGES))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.parquet.compression.codec", "zstd")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.hadoop.fs.s3a.endpoint", settings.s3_endpoint_url)
        .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", ssl)
        .config("spark.hadoop.fs.s3a.access.key", settings.s3_access_key)
        .config("spark.hadoop.fs.s3a.secret.key", settings.s3_secret_key)
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        )
    )
    return builder.getOrCreate()


def jdbc_url(settings: Settings) -> str:
    return (
        f"jdbc:postgresql://{settings.postgres_host}:{settings.postgres_port}"
        f"/{settings.postgres_db}"
    )


def jdbc_properties(settings: Settings) -> dict[str, str]:
    return {
        "user": settings.postgres_user,
        "password": settings.postgres_password,
        "driver": "org.postgresql.Driver",
    }
