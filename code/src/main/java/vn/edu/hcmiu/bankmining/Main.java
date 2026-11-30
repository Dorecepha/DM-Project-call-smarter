package vn.edu.hcmiu.bankmining;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.logging.Level;
import java.util.logging.Logger;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.eval.EvalResult;
import vn.edu.hcmiu.bankmining.eval.Evaluator;
import vn.edu.hcmiu.bankmining.eval.BusinessEval;
import vn.edu.hcmiu.bankmining.eval.DriftExperiment;
import vn.edu.hcmiu.bankmining.eval.Predictor;
import vn.edu.hcmiu.bankmining.model.CostConfig;
import vn.edu.hcmiu.bankmining.model.ModelFactory;
import vn.edu.hcmiu.bankmining.model.ModelIO;
import vn.edu.hcmiu.bankmining.model.ModelName;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.classifiers.Classifier;
import weka.core.Instances;

/**
 * Command-line entry point. See {@link #USAGE}.
 */
public final class Main {

    static final int EXIT_OK = 0;
    static final int EXIT_ERROR = 1;
    static final int EXIT_USAGE = 2;
    static final int EXIT_NOT_IMPLEMENTED = 3;

    static final String USAGE = String.join(System.lineSeparator(),
            "Call Smarter - predicting term-deposit subscriptions before each call (Java + Weka)",
            "",
            "Usage:",
            "  java -jar bankmining.jar preprocess --input <raw.csv> --out <dir> [--test-ratio 0.2] [--seed 1]",
            "  java -jar bankmining.jar preprocess --input <raw.csv> --out <dir> --no-split",
            "  java -jar bankmining.jar train      --train <train.arff> --model DECISIONTREE [--out output]",
            "  java -jar bankmining.jar evaluate   --train <train.arff> --test <test.arff> --model DECISIONTREE [--out output]",
            "  java -jar bankmining.jar drift      --input <raw.csv> --model DECISIONTREE [--out output]",
            "  java -jar bankmining.jar predict    --model output/DECISIONTREE --test <file.arff> [--out output]",
            "  java -jar bankmining.jar --help",
            "",
            "All paths may be absolute or relative to the current working directory.",
            "Models: DECISIONTREE (J48, Step 2), RANDOMFOREST and COSTSENSITIVE (Step 3).",
            "Model files are written to <out>/<MODEL>, e.g. output/DECISIONTREE.",
            "predict loads a saved model file (no training) and writes <out>/predictions_<MODEL>.csv.",
            "preprocess --no-split applies the same cleaning rules to any raw CSV and writes one file,",
            "<dir>/<csv name>.arff, ready for predict (e.g. a new month of calls or your own test file).",
            "",
            "Exit codes: 0 ok, 1 error, 2 bad arguments, 3 not implemented yet.");

    /** Kept in a field so the logger is not garbage-collected (which would drop the level). */
    private static final Logger NETLIB_LOG = Logger.getLogger("com.github.fommil");

    private Main() {
    }

    public static void main(String[] args) {
        // Weka's optional native maths library logs harmless warnings on startup; hide them.
        NETLIB_LOG.setLevel(Level.SEVERE);
        System.exit(run(args));
    }

    /** Runs the CLI and returns the exit code (separate from main() so it can be tested). */
    static int run(String[] args) {
        if (args.length == 0 || isHelp(args[0])) {
            System.out.println(USAGE);
            return args.length == 0 ? EXIT_USAGE : EXIT_OK;
        }
        String command = args[0].toLowerCase(Locale.ROOT);
        try {
            Map<String, String> opts = parseOptions(args);
            switch (command) {
                case "preprocess":
                    return preprocess(opts);
                case "train":
                    return train(opts);
                case "evaluate":
                    return evaluate(opts);
                case "drift":
                    return drift(opts);
                case "predict":
                    return predict(opts);
                default:
                    throw new UsageException("Unknown command '" + args[0] + "'");
            }
        } catch (UsageException e) {
            System.err.println("Error: " + e.getMessage());
            System.err.println();
            System.err.println(USAGE);
            return EXIT_USAGE;
        } catch (UnsupportedOperationException e) {
            System.err.println("Not implemented yet: " + e.getMessage());
            return EXIT_NOT_IMPLEMENTED;
        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            return EXIT_ERROR;
        }
    }

    // ── Commands ────────────────────────────────────────────────────────────

    private static int preprocess(Map<String, String> o) throws Exception {
        if (o.containsKey("no-split")) {
            return preprocessNoSplit(o);
        }
        allowOnly(o, "input", "out", "test-ratio", "seed");
        Path input = PathUtil.requireFile(require(o, "input"));
        Path out = PathUtil.ensureDir(require(o, "out"));
        double ratio = parseDouble(o, "test-ratio", Config.DEFAULT_TEST_RATIO);
        long seed = parseLong(o, "seed", Config.SEED);

        System.out.println("Reading " + input);
        Preprocessor.Split s = Preprocessor.run(input, out, ratio, seed);
        System.out.printf("train: %,d rows, %.2f%% yes -> %s%n",
                s.train.numInstances(), yesRate(s.train), out.resolve(Config.TRAIN_FILE));
        System.out.printf("test:  %,d rows, %.2f%% yes -> %s%n",
                s.test.numInstances(), yesRate(s.test), out.resolve(Config.TEST_FILE));
        return EXIT_OK;
    }

    /** {@code preprocess --no-split}: cleaning rules only, one output file, rows in file order. */
    private static int preprocessNoSplit(Map<String, String> o) throws Exception {
        allowOnly(o, "input", "out", "no-split");
        Path input = PathUtil.requireFile(require(o, "input"));
        Path out = PathUtil.ensureDir(require(o, "out"));

        System.out.println("Reading " + input + " (cleaning rules only, no split)");
        Path file = out.resolve(Preprocessor.noSplitFileName(input));
        Instances cleaned = Preprocessor.runNoSplit(input, file);
        System.out.printf("%,d rows, %.2f%% yes -> %s%n", cleaned.numInstances(), yesRate(cleaned), file);
        return EXIT_OK;
    }

    private static int train(Map<String, String> o) throws Exception {
        allowOnly(o, "train", "model", "out");
        Path trainFile = PathUtil.requireFile(require(o, "train"));
        ModelName name = parseModel(require(o, "model"));
        Path out = PathUtil.ensureDir(o.getOrDefault("out", Config.DEFAULT_OUTPUT_DIR));

        Instances train = DataLoader.loadArff(trainFile);
        Classifier model = ModelFactory.create(name, train);
        long buildNanos = Evaluator.timeBuild(model, train);
        Path file = ModelIO.save(model, train, out, name);
        System.out.printf("Trained %s on %,d rows in %.1f ms -> %s%n",
                name, train.numInstances(), buildNanos / 1e6, file);
        return EXIT_OK;
    }

    private static int evaluate(Map<String, String> o) throws Exception {
        allowOnly(o, "train", "test", "model", "out");
        Path trainFile = PathUtil.requireFile(require(o, "train"));
        Path testFile = PathUtil.requireFile(require(o, "test"));
        ModelName name = parseModel(require(o, "model"));
        Path out = PathUtil.ensureDir(o.getOrDefault("out", Config.DEFAULT_OUTPUT_DIR));

        Instances train = DataLoader.loadArff(trainFile);
        Instances test = DataLoader.loadArff(testFile);   // header check: Evaluator.evaluateOnTest

        Classifier model = ModelFactory.create(name, train);
        Evaluator.Report report = Evaluator.evaluate(name.name(), model, train, test);
        Evaluator.writeResults(out, report.rows);
        for (EvalResult r : report.rows) {
            System.out.println(r.summary());
        }
        System.out.printf("Wrote %d rows (same model + setting rows are replaced) -> %s%n",
                report.rows.size(), out.resolve(Evaluator.RESULTS_FILE));

        // Business view on the test file, from the same trained model (decisions.md #16).
        BusinessEval.Summary b = BusinessEval.run(name.name(), report.holdout.pYes, test, out);
        System.out.printf("%nBusiness view (%s, %,d test clients, %,d subscribers):%n", name, b.clients, b.subscribers);
        System.out.printf("  calling the top 10%% / 20%% / 50%% reaches %.1f%% / %.1f%% / %.1f%% of subscribers"
                + " (random order: 10 / 20 / 50%%); lift at 10%% = %.2f; ALIFT = %.3f%n",
                100 * b.reachedAt10, 100 * b.reachedAt20, 100 * b.reachedAt50, b.liftAt10, b.alift);
        for (int k = 0; k < CostConfig.RATIO_SWEEP.length; k++) {
            System.out.printf("  missed subscriber = %.0f wasted calls: cheapest is to call the top %.1f%%"
                    + " (cost %.3f per client)%n", CostConfig.RATIO_SWEEP[k], 100 * b.bestShare[k], b.bestCost[k]);
        }
        System.out.println("  -> lift_" + name + ".csv, cost_" + name + ".csv, call_list_" + name + ".csv, "
                + BusinessEval.SUMMARY_FILE + " in " + out);
        return EXIT_OK;
    }

    private static int drift(Map<String, String> o) throws Exception {
        allowOnly(o, "input", "model", "out");
        Path input = PathUtil.requireFile(require(o, "input"));
        ModelName name = parseModel(require(o, "model"));
        Path out = PathUtil.ensureDir(o.getOrDefault("out", Config.DEFAULT_OUTPUT_DIR));

        System.out.println("Reading " + input + " (cleaning rules, no split: rows stay in date order)");
        Instances cleaned = Preprocessor.applyCleaningRules(DataLoader.loadCsv(input));
        System.out.printf("Drift experiment for %s on %,d calls (the rolling schemes retrain %d times each)%n",
                name, cleaned.numInstances(), (DriftExperiment.TEST_ROWS + DriftExperiment.STEP - 1) / DriftExperiment.STEP);
        DriftExperiment.run(cleaned, name.name(), ModelFactory.create(name, cleaned), out);
        System.out.println("Wrote " + out.resolve(DriftExperiment.DRIFT_FILE));
        return EXIT_OK;
    }

    private static int predict(Map<String, String> o) throws Exception {
        allowOnly(o, "model", "test", "out");
        Path modelFile = resolveModelFile(require(o, "model"));
        Path testFile = PathUtil.requireFile(require(o, "test"));
        Path out = PathUtil.ensureDir(o.getOrDefault("out", Config.DEFAULT_OUTPUT_DIR));
        String modelName = modelFile.getFileName().toString();

        ModelIO.Loaded loaded = ModelIO.load(modelFile);
        Instances data = DataLoader.loadArffForPrediction(testFile);
        System.out.printf("Scoring %,d rows of %s with the saved model %s (no training)%n",
                data.numInstances(), testFile, modelFile);
        Predictor.Result r = Predictor.predict(loaded, data);
        Path file = Predictor.write(modelName, r, out);

        long predYes = java.util.Arrays.stream(r.predicted).filter(Config.POSITIVE_CLASS::equals).count();
        System.out.printf("Predicted yes for %,d of %,d rows (most probable class)%n", predYes, data.numInstances());
        int[] c = Predictor.confusion(r);   // tp, fp, fn, tn
        int known = c[0] + c[1] + c[2] + c[3];
        if (known > 0) {
            double precision = c[0] + c[1] == 0 ? Double.NaN : (double) c[0] / (c[0] + c[1]);
            double recall = c[0] + c[2] == 0 ? Double.NaN : (double) c[0] / (c[0] + c[2]);
            System.out.printf(Locale.ROOT, "Against the y column (%,d rows): accuracy %.2f%% | P(yes) %.4f | R(yes) %.4f"
                    + " | TP %d FP %d FN %d TN %d%n", known, 100.0 * (c[0] + c[3]) / known, precision, recall,
                    c[0], c[1], c[2], c[3]);
        }
        System.out.println("Wrote " + file);
        return EXIT_OK;
    }

    /** {@code --model} of predict: a model file path, or a bare model name meaning output/NAME. */
    private static Path resolveModelFile(String arg) throws Exception {
        Path p = PathUtil.resolve(arg);
        if (java.nio.file.Files.isRegularFile(p)) {
            return p;
        }
        try {
            ModelName name = ModelName.parse(arg);
            return PathUtil.requireFile(Config.DEFAULT_OUTPUT_DIR + "/" + name.name());
        } catch (IllegalArgumentException e) {
            return PathUtil.requireFile(arg);   // fails with "file not found" for the path given
        }
    }

    // ── Argument parsing (plain Java, no libraries) ──────────────────────────

    static final class UsageException extends Exception {
        UsageException(String msg) {
            super(msg);
        }
    }

    private static boolean isHelp(String a) {
        return a.equals("--help") || a.equals("-h") || a.equals("help");
    }

    /** Options that are switches and take no value. */
    private static final Set<String> FLAGS = Set.of("no-split");

    /** Parses {@code --key value} pairs (and {@link #FLAGS}) after the command name. */
    static Map<String, String> parseOptions(String[] args) throws UsageException {
        Map<String, String> opts = new HashMap<>();
        for (int i = 1; i < args.length; i++) {
            String a = args[i];
            if (!a.startsWith("--") || a.length() == 2) {
                throw new UsageException("Unexpected argument '" + a + "' (options look like --name value)");
            }
            String key = a.substring(2);
            if (FLAGS.contains(key)) {
                if (opts.put(key, "true") != null) {
                    throw new UsageException("Option --" + key + " given twice");
                }
                continue;
            }
            if (i + 1 >= args.length || args[i + 1].startsWith("--")) {
                throw new UsageException("Option --" + key + " needs a value");
            }
            if (opts.put(key, args[++i]) != null) {
                throw new UsageException("Option --" + key + " given twice");
            }
        }
        return opts;
    }

    private static void allowOnly(Map<String, String> o, String... allowed) throws UsageException {
        Set<String> ok = Set.of(allowed);
        for (String k : o.keySet()) {
            if (!ok.contains(k)) {
                throw new UsageException("Unknown option --" + k);
            }
        }
    }

    private static String require(Map<String, String> o, String key) throws UsageException {
        String v = o.get(key);
        if (v == null) {
            throw new UsageException("Missing required option --" + key);
        }
        return v;
    }

    private static ModelName parseModel(String s) throws UsageException {
        try {
            return ModelName.parse(s);
        } catch (IllegalArgumentException e) {
            throw new UsageException(e.getMessage());
        }
    }

    private static double parseDouble(Map<String, String> o, String key, double def) throws UsageException {
        String v = o.get(key);
        if (v == null) {
            return def;
        }
        try {
            double d = Double.parseDouble(v);
            if (!(d > 0 && d < 1)) {
                throw new UsageException("--" + key + " must be between 0 and 1, got " + v);
            }
            return d;
        } catch (NumberFormatException e) {
            throw new UsageException("--" + key + " must be a number, got '" + v + "'");
        }
    }

    private static long parseLong(Map<String, String> o, String key, long def) throws UsageException {
        String v = o.get(key);
        if (v == null) {
            return def;
        }
        try {
            return Long.parseLong(v);
        } catch (NumberFormatException e) {
            throw new UsageException("--" + key + " must be an integer, got '" + v + "'");
        }
    }

    private static double yesRate(Instances d) {
        if (d.numInstances() == 0) {
            return Double.NaN;
        }
        int yes = DataLoader.positiveClassIndex(d);
        return 100.0 * d.attributeStats(d.classIndex()).nominalCounts[yes] / d.numInstances();
    }
}
