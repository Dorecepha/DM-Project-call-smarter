package vn.edu.hcmiu.bankmining.eval;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import vn.edu.hcmiu.bankmining.Config;
import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.util.CsvFiles;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.core.Instances;

/**
 * Drift over time (docs/finish-plan.md, B2 / E2). The rows of the raw file are in date order (May
 * 2008 &ndash; Nov 2010) and the yes-rate climbs from ~2&ndash;7% to ~50%. The random split of
 * {@link Preprocessor} mixes all periods, so its scores are optimistic for a bank that always
 * predicts the <i>future</i> from the past. This experiment scores one model four ways, all on the
 * cleaned data in date order:
 * <ol>
 *   <li>{@code random_80_20}: the stratified random split used everywhere else (reference);</li>
 *   <li>{@code chrono_80_20}: train on the first 80% of the calls, test on the last 20%;</li>
 *   <li>{@code rolling_sliding}: the rolling-window test of Moro, Cortez &amp; Rita (2014): train on
 *       the {@link #WINDOW} calls just before a block of {@link #STEP} calls, predict that block,
 *       slide forward by {@link #STEP}, over the last {@link #TEST_ROWS} calls (130 retrainings;
 *       the paper's W = 20,000, K = 10, L = 1,293);</li>
 *   <li>{@code rolling_expanding}: the same blocks, but each model is trained on <i>all</i> earlier
 *       calls. Comparing 3 with 4 answers decisions.md #17: is recent history better than all of it?</li>
 * </ol>
 * The rolling predictions of all blocks are pooled into one evaluation. Rows go to
 * {@code outDir/drift.csv} (same columns as {@code results.csv}; build and predict times are per
 * retraining for the rolling schemes).
 */
public final class DriftExperiment {

    public static final String DRIFT_FILE = "drift.csv";

    /** Training window of the rolling test (Moro et al. 2014: W = 20,000 contacts). */
    public static final int WINDOW = 20000;
    /** Calls predicted per retraining (Moro et al. 2014: K = 10). */
    public static final int STEP = 10;
    /** Most recent calls used as the rolling test set (Moro et al. 2014: L = 1,293). */
    public static final int TEST_ROWS = 1293;

    private DriftExperiment() {
    }

    /**
     * Chronological split: the first {@code trainFraction} of the rows (in file order) for
     * training, the rest for testing. Must run on the cleaned data BEFORE any shuffling.
     */
    public static Instances[] chronologicalSplit(Instances cleaned, double trainFraction) {
        if (!(trainFraction > 0 && trainFraction < 1)) {
            throw new IllegalArgumentException("train fraction must be between 0 and 1, got " + trainFraction);
        }
        int n = (int) Math.round(cleaned.numInstances() * trainFraction);
        Instances train = new Instances(cleaned, 0, n);
        Instances test = new Instances(cleaned, n, cleaned.numInstances() - n);
        train.setRelationName(cleaned.relationName() + "-chrono-train");
        test.setRelationName(cleaned.relationName() + "-chrono-test");
        return new Instances[]{train, test};
    }

    /**
     * Runs the four schemes for {@code model} (untrained; copied for every training) and writes
     * them to {@code outDir/drift.csv}.
     */
    public static List<EvalResult> run(Instances cleaned, String modelName, Classifier model, Path outDir)
            throws Exception {
        if (cleaned.numInstances() <= WINDOW + TEST_ROWS) {
            throw new IllegalArgumentException("Need more than " + (WINDOW + TEST_ROWS) + " rows, got "
                    + cleaned.numInstances());
        }
        List<EvalResult> rows = new ArrayList<>();

        Preprocessor.Split random = Preprocessor.split(cleaned, Config.DEFAULT_TEST_RATIO, Config.SEED);
        rows.add(rename(Evaluator.evaluateOnTest(modelName, model, random.train, random.test).result,
                "random_80_20"));
        log(rows, "test yes-rate " + pct(random.test));

        Instances[] chrono = chronologicalSplit(cleaned, 1 - Config.DEFAULT_TEST_RATIO);
        rows.add(rename(Evaluator.evaluateOnTest(modelName, model, chrono[0], chrono[1]).result,
                "chrono_80_20"));
        log(rows, "train yes-rate " + pct(chrono[0]) + ", test yes-rate " + pct(chrono[1]));

        rows.add(rolling(modelName, model, cleaned, true));
        log(rows, "last " + TEST_ROWS + " calls yes-rate "
                + pct(new Instances(cleaned, cleaned.numInstances() - TEST_ROWS, TEST_ROWS)));
        rows.add(rolling(modelName, model, cleaned, false));
        log(rows, "");

        List<String> csv = new ArrayList<>();
        for (EvalResult r : rows) {
            csv.add(r.toCsvRow());
        }
        CsvFiles.upsert(outDir.resolve(DRIFT_FILE), EvalResult.CSV_HEADER, csv, 2);
        return rows;
    }

    /** One rolling test over the last {@link #TEST_ROWS} rows, in blocks of {@link #STEP}. */
    static EvalResult rolling(String modelName, Classifier model, Instances data, boolean sliding)
            throws Exception {
        int n = data.numInstances();
        int testStart = n - TEST_ROWS;
        Evaluation eval = new Evaluation(new Instances(data, testStart - WINDOW, WINDOW));
        long buildNanos = 0;
        long predictNanos = 0;
        int updates = 0;
        for (int start = testStart; start < n; start += STEP) {
            int end = Math.min(start + STEP, n);
            int from = sliding ? start - WINDOW : 0;
            Instances train = new Instances(data, from, start - from);
            Instances block = new Instances(data, start, end - start);
            Classifier copy = AbstractClassifier.makeCopy(model);
            buildNanos += Evaluator.timeBuild(copy, train);
            predictNanos += Evaluator.timePredict(copy, block);
            eval.evaluateModel(copy, block);
            updates++;
        }
        return Evaluator.toResult(modelName, sliding ? "rolling_sliding" : "rolling_expanding", data,
                TEST_ROWS, eval, buildNanos / 1e6 / updates, predictNanos / 1e6 / updates);
    }

    private static EvalResult rename(EvalResult r, String setting) {
        return new EvalResult(r.model, setting, r.rows, r.accuracy, r.precisionYes, r.recallYes, r.f1Yes,
                r.rocAuc, r.prAuc, r.buildMs, r.predictMs, r.confusionMatrix);
    }

    private static void log(List<EvalResult> rows, String extra) {
        EvalResult r = rows.get(rows.size() - 1);
        System.out.printf("%-18s ROC-AUC %.4f | PR-AUC %.4f | recall(yes) %.4f   %s%n",
                r.setting, r.rocAuc, r.prAuc, r.recallYes, extra);
    }

    private static String pct(Instances d) {
        int yes = DataLoader.positiveClassIndex(d);
        return String.format("%.1f%%", 100.0 * d.attributeStats(d.classIndex()).nominalCounts[yes] / d.numInstances());
    }
}
