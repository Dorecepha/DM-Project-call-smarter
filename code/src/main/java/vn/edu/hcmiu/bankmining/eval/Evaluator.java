package vn.edu.hcmiu.bankmining.eval;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import vn.edu.hcmiu.bankmining.Config;
import vn.edu.hcmiu.bankmining.data.DataLoader;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.evaluation.NominalPrediction;
import weka.classifiers.evaluation.Prediction;
import weka.classifiers.rules.ZeroR;
import weka.core.Instance;
import weka.core.Instances;

/**
 * Step 4: evaluation of one model.
 *
 * <p>Build time and prediction time are measured separately using {@link #timeBuild}
 * and {@link #timePredict}.
 */
public final class Evaluator {

    public static final int DEFAULT_FOLDS = 10;
    public static final String RESULTS_FILE = "results.csv";

    private Evaluator() {
    }

    /** Trains {@code model} on {@code train}; returns the build time in nanoseconds. */
    public static long timeBuild(Classifier model, Instances train) throws Exception {
        long t0 = System.nanoTime();
        model.buildClassifier(train);
        return System.nanoTime() - t0;
    }

    /** Predicts every row of {@code data}; returns the total prediction time in nanoseconds. */
    public static long timePredict(Classifier model, Instances data) throws Exception {
        long t0 = System.nanoTime();
        for (Instance x : data) {
            model.distributionForInstance(x);
        }
        return System.nanoTime() - t0;
    }

    /**
     * Stratified k-fold cross-validation on the training file using {@link Config#SEED}.
     * Build and prediction times are reported as the mean per fold in milliseconds.
     */
    public static EvalResult crossValidate(
            String modelName, Classifier model, Instances train, int folds) throws Exception {
        Random rnd = new Random(Config.SEED);
        Instances shuffled = new Instances(train);
        shuffled.randomize(rnd);
        if (shuffled.classAttribute().isNominal()) {
            shuffled.stratify(folds);
        }

        Evaluation eval = new Evaluation(shuffled);
        long totalBuildNanos = 0;
        long totalPredictNanos = 0;

        for (int i = 0; i < folds; i++) {
            Instances foldTrain = shuffled.trainCV(folds, i, rnd);
            Instances foldTest = shuffled.testCV(folds, i);
            eval.setPriors(foldTrain);

            Classifier copy = AbstractClassifier.makeCopy(model);
            totalBuildNanos += timeBuild(copy, foldTrain);
            totalPredictNanos += timePredict(copy, foldTest);
            eval.evaluateModel(copy, foldTest);
        }

        double meanBuildMs = totalBuildNanos / 1e6 / folds;
        double meanPredictMs = totalPredictNanos / 1e6 / folds;
        return toResult(modelName, "cv" + folds, train, train.numInstances(),
                eval, meanBuildMs, meanPredictMs);
    }

    /**
     * Trains a fresh copy of {@code model} on the whole training file and evaluates it
     * on the separate test file. Besides the metrics, the result keeps the trained model and the
     * predicted probability of "yes" for each test row, for {@link BusinessEval}.
     */
    public static HoldoutResult evaluateOnTest(
            String modelName, Classifier model, Instances train, Instances test) throws Exception {
        Classifier copy = AbstractClassifier.makeCopy(model);
        long buildNanos = timeBuild(copy, train);
        long predictNanos = timePredict(copy, test);

        Evaluation eval = new Evaluation(train);
        eval.evaluateModel(copy, test);

        EvalResult result = toResult(modelName, "test", train, test.numInstances(),
                eval, buildNanos / 1e6, predictNanos / 1e6);

        // Evaluation keeps one prediction per test row, in file order.
        int yes = DataLoader.positiveClassIndex(train);
        List<Prediction> preds = eval.predictions();
        double[] pYes = new double[preds.size()];
        for (int i = 0; i < pYes.length; i++) {
            pYes[i] = ((NominalPrediction) preds.get(i)).distribution()[yes];
        }
        return new HoldoutResult(result, copy, pYes);
    }

    /**
     * ZeroR baseline (always predicts the majority class "no"), evaluated with both
     * 10-fold CV on {@code train} and hold-out evaluation on {@code test}.
     */
    public static List<EvalResult> baseline(Instances train, Instances test) throws Exception {
        EvalResult cv = crossValidate("ZeroR", new ZeroR(), train, DEFAULT_FOLDS);
        EvalResult holdout = evaluateOnTest("ZeroR", new ZeroR(), train, test).result;
        return List.of(cv, holdout);
    }

    /** Writes one result row; see {@link #writeResults(Path, List)}. */
    public static void writeResults(Path outDir, EvalResult result) throws Exception {
        writeResults(outDir, List.of(result));
    }

    /**
     * Writes result rows to {@code outDir/results.csv}. There is one row per (model, setting):
     * a row whose model and setting are already in the file replaces the old row in place, and
     * new rows are added at the end. So re-running {@code evaluate}, or running it once per
     * model, never duplicates rows (ZeroR is written by every run, but stays two rows).
     *
     * @throws IllegalStateException if the file has a different header (an older column set);
     *         delete or rename the old file and run again
     */
    public static void writeResults(Path outDir, List<EvalResult> results) throws Exception {
        Files.createDirectories(outDir);
        Path csv = outDir.resolve(RESULTS_FILE);

        Map<String, String> rows = new LinkedHashMap<>();   // key "model,setting" -> CSV row
        if (Files.exists(csv) && Files.size(csv) > 0) {
            List<String> lines = Files.readAllLines(csv, StandardCharsets.UTF_8);
            if (!lines.get(0).equals(EvalResult.CSV_HEADER)) {
                throw new IllegalStateException(csv + " has a different header than "
                        + EvalResult.CSV_HEADER + "; delete or rename it and run again");
            }
            for (String line : lines.subList(1, lines.size())) {
                if (!line.isBlank()) {
                    rows.put(key(line), line);
                }
            }
        }
        for (EvalResult r : results) {
            String line = r.toCsvRow();
            rows.put(key(line), line);
        }

        List<String> out = new ArrayList<>();
        out.add(EvalResult.CSV_HEADER);
        out.addAll(rows.values());
        Files.write(csv, out, StandardCharsets.UTF_8);
    }

    /** The first two CSV columns, model and setting, identify a row. */
    private static String key(String csvRow) {
        String[] f = csvRow.split(",", 3);
        return f[0] + "," + (f.length > 1 ? f[1] : "");
    }

    private static EvalResult toResult(
            String modelName,
            String setting,
            Instances header,
            int rows,
            Evaluation eval,
            double buildMs,
            double predictMs) throws Exception {
        int yes = DataLoader.positiveClassIndex(header);
        return new EvalResult(
                modelName,
                setting,
                rows,
                eval.pctCorrect(),
                eval.precision(yes),
                eval.recall(yes),
                eval.fMeasure(yes),
                eval.areaUnderROC(yes),
                eval.areaUnderPRC(yes),
                buildMs,
                predictMs,
                eval.toMatrixString("Confusion matrix (rows = actual, columns = predicted)"));
    }
}
