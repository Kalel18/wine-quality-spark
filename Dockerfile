FROM eclipse-temurin:11-jdk

WORKDIR /app

RUN apt-get update && apt-get install -y wget tar && rm -rf /var/lib/apt/lists/*

RUN wget https://archive.apache.org/dist/spark/spark-3.5.1/spark-3.5.1-bin-hadoop3.tgz && \
    tar -xzf spark-3.5.1-bin-hadoop3.tgz && \
    mv spark-3.5.1-bin-hadoop3 spark && \
    rm spark-3.5.1-bin-hadoop3.tgz

ENV SPARK_HOME=/app/spark
ENV PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin

COPY target/wine-quality-spark-1.0.jar /app/wine-quality-spark-1.0.jar
COPY model/wine_model /app/model/wine_model
COPY data/ValidationDataset.csv /app/ValidationDataset.csv

ENTRYPOINT ["spark-submit", "--class", "com.cs643.PredictWineQuality", "--master", "local[*]", "/app/wine-quality-spark-1.0.jar", "/app/ValidationDataset.csv"]
