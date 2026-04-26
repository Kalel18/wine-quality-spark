package com.cs643;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.classification.LogisticRegression;
import org.apache.spark.ml.classification.LogisticRegressionModel;

public class TrainWineModel {

     public static void main(String[] args) throws Exception {
        SparkSession spark = SparkSession.builder()
                .appName("Wine Quality Training")
                .getOrCreate();

        Dataset<Row> data = spark.read()
        .option("header", "true")
        .option("inferSchema", "true")
        .option("sep", ";")
        .option("quote", "\"")
        .csv("/home/ubuntu/TrainingDataset.csv");
        
	String[] cleanNames = new String[data.columns().length];

            for (int i = 0; i < data.columns().length; i++) {
              cleanNames[i] = data.columns()[i].replace("\"", "").trim();
                       }

        data = data.toDF(cleanNames);
	data.printSchema();
        data.show(5);
        String[] featureCols = data.columns();
        featureCols = java.util.Arrays.copyOfRange(featureCols, 0, featureCols.length - 1);

        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(featureCols)
                .setOutputCol("features");

        Dataset<Row> output = assembler.transform(data)
                .withColumnRenamed("quality", "label");

        LogisticRegression lr = new LogisticRegression()
                .setMaxIter(100)
                .setRegParam(0.1);

        LogisticRegressionModel model = lr.fit(output);

        model.write().overwrite().save("file:///home/ubuntu/pa2-wine-quality/model/wine_model");

        spark.stop();
    }
}
