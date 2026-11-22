package vn.edu.hcmiu.bankmining;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.logging.Level;
import java.util.logging.Logger;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.eval.EvalResult;
import vn.edu.hcmiu.bankmining.eval.Evaluator;
import vn.edu.hcmiu.bankmining.eval.HoldoutResult;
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
            "  java -jar bankmining.jar train      --train <train.arff> --model DECISIONTREE [--out output]",
            "  java -jar bankmining.jar evaluate   --train <train.arff> --test <test.arff> --model DECISIONTREE [--out output]",
            "  java -jar bankmining.jar --help",
            "",
            "All paths may be absolute or relative to the current working directory.",
            "Models: DECISIONTREE (J48), STEP3_MODEL, COSTSENSITIVE (Step 3, not implemented yet).",
            "Model files are written to <out>/<MODEL>, e.g. output/DECISIONTREE.",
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

    private static int train(Map<String, String> o) throws Exception {
        allowOnly(o, "train", "model", "out");
        Path trainFile = PathUtil.requireFile(require(o, "train"));
        ModelName name = parseModel(require(o, "model"));
        Path out = PathUtil.ensureDir(o.getOrDefault("out", Config.DEFAULT_OUTPUT_DIR));

        Instances train = DataLoader.loadArff(trainFile);
        Classifier model = ModelFactory.create(name);
        long buildNanos = Evaluator.timeBuild(model, train);
        Path file = ModelIO.save(model, out, name);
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
        Instances test = DataLoader.loadArff(testFile);
        if (!train.equalHeaders(test)) {
            throw new IllegalArgumentException(
                    "Train and test headers do not match: " + train.equalHeadersMsg(test));
        }

        Classifier model = ModelFactory.create(name);
        EvalResult modelCv = Evaluator.crossValidate(name.name(), model, train, Evaluator.DEFAULT_FOLDS);
        HoldoutResult modelTest = Evaluator.evaluateOnTest(name.name(), model, train, test);
        // TODO(Nhu): U4 - call BusinessEval with modelTest.model (already trained on the whole
        //  train file) and modelTest.pYes, so the lift/profit curves use the same fit as results.csv.

        List<EvalResult> all = new ArrayList<>();
        all.add(modelCv);
        all.add(modelTest.result);
        all.addAll(Evaluator.baseline(train, test));
        Evaluator.writeResults(out, all);
        for (EvalResult r : all) {
            System.out.printf("=== %s (%s, %,d rows) ===%n", r.model, r.setting, r.rows);
            System.out.printf("accuracy %.2f%% | P(yes) %.4f | R(yes) %.4f | F1(yes) %.4f | ROC-AUC %.4f | PR-AUC %.4f%n",
                    r.accuracy, r.precisionYes, r.recallYes, r.f1Yes, r.rocAuc, r.prAuc);
            System.out.printf("build %.2f ms | predict %.2f ms%n%s%n",
                    r.buildMs, r.predictMs, r.confusionMatrix);
        }
        System.out.printf("Wrote %d rows (same model + setting rows are replaced) -> %s%n",
                all.size(), out.resolve(Evaluator.RESULTS_FILE));
        return EXIT_OK;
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

    /** Parses {@code --key value} pairs after the command name. */
    static Map<String, String> parseOptions(String[] args) throws UsageException {
        Map<String, String> opts = new HashMap<>();
        for (int i = 1; i < args.length; i++) {
            String a = args[i];
            if (!a.startsWith("--") || a.length() == 2) {
                throw new UsageException("Unexpected argument '" + a + "' (options look like --name value)");
            }
            String key = a.substring(2);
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
        int yes = DataLoader.positiveClassIndex(d);
        if (d.numInstances() == 0) {
            return Double.NaN;
        }
        int n = 0;
        for (int i = 0; i < d.numInstances(); i++) {
            if ((int) d.instance(i).classValue() == yes) {
                n++;
            }
        }
        return 100.0 * n / d.numInstances();
    }
}
