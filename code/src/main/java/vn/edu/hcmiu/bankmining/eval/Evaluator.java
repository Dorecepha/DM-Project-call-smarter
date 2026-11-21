package vn.edu.hcmiu.bankmining.eval;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Random;

import vn.edu.hcmiu.bankmining.Config;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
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
     * on the separate test file.
     */
    public static EvalResult evaluateOnTest(
            String modelName, Classifier model, Instances train, Instances test) throws Exception {
        Classifier copy = AbstractClassifier.makeCopy(model);
        long buildNanos = timeBuild(copy, train);
        long predictNanos = timePredict(copy, test);

        Evaluation eval = new Evaluation(train);
        eval.evaluateModel(copy, test);

        return toResult(modelName, "test", train, test.numInstances(),
                eval, buildNanos / 1e6, predictNanos / 1e6);
    }

    /**
     * ZeroR baseline (always predicts the majority class "no"), evaluated with both
     * 10-fold CV on {@code train} and hold-out evaluation on {@code test}.
     */
    public static List<EvalResult> baseline(Instances train, Instances test) throws Exception {
        EvalResult cv = crossValidate("ZeroR", new ZeroR(), train, DEFAULT_FOLDS);
        EvalResult holdout = evaluateOnTest("ZeroR", new ZeroR(), train, test);
        return List.of(cv, holdout);
    }

    /**
     * Appends one result row to {@code outDir/results.csv}, writing the header only if
     * the file does not exist yet or is empty.
     */
    public static void writeResults(Path outDir, EvalResult result) throws Exception {
        Files.createDirectories(outDir);
        Path csv = outDir.resolve(RESULTS_FILE);
        boolean writeHeader = !Files.exists(csv) || Files.size(csv) == 0;

        try (BufferedWriter out = Files.newBufferedWriter(
                csv, StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
            if (writeHeader) {
                out.write(EvalResult.CSV_HEADER);
                out.newLine();
            }
            out.write(result.toCsvRow());
            out.newLine();
        }
    }

    private static EvalResult toResult(
            String modelName,
            String setting,
            Instances header,
            int rows,
            Evaluation eval,
            double buildMs,
            double predictMs) throws Exception {
        int yes = header.classAttribute().indexOfValue("yes");
        if (yes < 0) {
            throw new IllegalArgumentException("Class attribute has no 'yes' value");
        }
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