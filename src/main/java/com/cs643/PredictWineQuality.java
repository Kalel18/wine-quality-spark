package com.cs643;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.classification.LogisticRegressionModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;

public class PredictWineQuality {
    public static void main(String[] args) {

        if (args.length < 1) {
            System.out.println("Usage: PredictWineQuality <input-csv-path>");
            System.exit(1);
        }

        String inputPath = args[0];

        SparkSession spark = SparkSession.builder()
                .appName("Wine Quality Prediction")
                .master("local[*]")
                .getOrCreate();

        Dataset<Row> data = spark.read()
                .option("header", "true")
                .option("inferSchema", "true")
                .option("sep", ";")
                .option("quote", "\"")
                .csv(inputPath);

        String[] cleanNames = new String[data.columns().length];
        for (int i = 0; i < data.columns().length; i++) {
            cleanNames[i] = data.columns()[i].replace("\"", "").trim();
        }
        data = data.toDF(cleanNames);

        String[] featureCols = new String[data.columns().length - 1];
        for (int i = 0; i < data.columns().length - 1; i++) {
            featureCols[i] = data.columns()[i];
        }

        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(featureCols)
                .setOutputCol("features");

        Dataset<Row> preparedData = assembler.transform(data)
                .withColumnRenamed("quality", "label");

        LogisticRegressionModel model =
                LogisticRegressionModel.load("/app/model/wine_model");

        Dataset<Row> predictions = model.transform(preparedData);

        MulticlassClassificationEvaluator evaluator =
                new MulticlassClassificationEvaluator()
                        .setLabelCol("label")
                        .setPredictionCol("prediction")
                        .setMetricName("f1");

        double f1 = evaluator.evaluate(predictions);

        System.out.println("F1 Score = " + f1);

        spark.stop();
    }
}
