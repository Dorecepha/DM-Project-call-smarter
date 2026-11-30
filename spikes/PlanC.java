import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Collectors;

import vn.edu.hcmiu.bankmining.Config;
import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.eval.DriftExperiment;
import vn.edu.hcmiu.bankmining.eval.EvalResult;
import vn.edu.hcmiu.bankmining.eval.Evaluator;
import vn.edu.hcmiu.bankmining.model.ModelFactory;
import vn.edu.hcmiu.bankmining.model.ModelName;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.meta.FilteredClassifier;
import weka.core.Instances;
import weka.filters.unsupervised.attribute.Remove;

/**
 * Improvement plan, part C (strong PC). Not graded code, not in the submission. Uses the graded
 * classes from bankmining.jar unchanged, so every model is exactly the one in the report.
 *
 * <pre>
 * java -cp bankmining.jar spikes/PlanC.java ablation data/train.arff data/bank-additional-full.csv THREADS &gt; m4_c1_ablation.csv
 * java -cp bankmining.jar spikes/PlanC.java null     data/train.arff THREADS                          &gt; m4_c2_null_test.csv
 * java -cp bankmining.jar spikes/PlanC.java timing   data/train.arff data/test.arff                   &gt; m4_c3_timings.csv
 * java -cp bankmining.jar spikes/PlanC.java compare  reference results/freeze_c4
 * </pre>
 *
 * <ul>
 * <li><b>C1 ablation (decision #19)</b>: J48 and RF with the 5 macro columns removed, and with those
 * plus {@code month} removed, by a {@code Remove} filter inside {@code FilteredClassifier} (so it is
 * re-applied in every fold). 10-fold CV on train.arff, and the four drift schemes (random,
 * chronological, rolling sliding / expanding) on the cleaned raw file. The "full" variant is the CV
 * only: it must equal results.csv, which checks the set-up.</li>
 * <li><b>C2 null test (decision #20)</b>: the class column of train.arff shuffled (seeds 1 to 5),
 * then 10-fold CV with J48 and RF. A pipeline without leaks gives ROC-AUC about 0.5.</li>
 * <li><b>C3 timings</b>: per model, one warm-up, then 5 repeats of building on the whole train.arff
 * and predicting the whole test.arff. Run it alone on a quiet PC.</li>
 * <li><b>C4 compare</b>: compares a new freeze run with the frozen one. Every metric column and every
 * business / lift / cost / call-list file must be identical; only the times may differ.</li>
 * </ul>
 * Progress goes to stderr, the CSV to stdout.
 */
public class PlanC {

    static final String[] MACRO = {"emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"};
    static final ModelName[] PLAIN = {ModelName.DECISIONTREE, ModelName.RANDOMFOREST};

    /** The CSV goes here (the real stdout); everything else, including the graded classes' own
     *  progress lines, is sent to stderr so it cannot end up inside the CSV. */
    static PrintStream csv = System.out;

    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            throw new IllegalArgumentException("mode: ablation | null | timing | compare");
        }
        if (!args[0].equals("compare")) {
            System.setOut(System.err);
        }
        switch (args[0]) {
            case "ablation": ablation(Paths.get(args[1]), Paths.get(args[2]), Integer.parseInt(args[3])); break;
            case "null": nullTest(Paths.get(args[1]), Integer.parseInt(args[2])); break;
            case "timing": timing(Paths.get(args[1]), Paths.get(args[2])); break;
            case "compare": System.exit(compare(Paths.get(args[1]), Paths.get(args[2]))); break;
            default: throw new IllegalArgumentException("unknown mode " + args[0]);
        }
    }

    // ── C1 ──────────────────────────────────────────────────────────────────────────────────────

    static Classifier withoutColumns(ModelName name, Instances header, List<String> drop) throws Exception {
        Classifier base = ModelFactory.create(name, header);
        if (drop.isEmpty()) {
            return base;
        }
        int[] idx = new int[drop.size()];
        for (int i = 0; i < idx.length; i++) {
            idx[i] = DataLoader.requireAttribute(header, drop.get(i)).index();
        }
        Remove remove = new Remove();
        remove.setAttributeIndicesArray(idx);
        FilteredClassifier fc = new FilteredClassifier();
        fc.setFilter(remove);
        fc.setClassifier(base);
        fc.setDoNotCheckForModifiedClassAttribute(true);
        return fc;
    }

    static void ablation(Path trainFile, Path rawCsv, int threads) throws Exception {
        Instances train = DataLoader.loadArff(trainFile);
        Instances cleaned = Preprocessor.applyCleaningRules(DataLoader.loadCsv(rawCsv));
        Map<String, List<String>> variants = new LinkedHashMap<>();
        variants.put("full", List.of());
        variants.put("no_macro", List.of(MACRO));
        List<String> noMonth = new ArrayList<>(List.of(MACRO));
        noMonth.add("month");
        variants.put("no_macro_month", noMonth);

        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, threads));
        List<Future<List<String>>> jobs = new ArrayList<>();
        for (ModelName m : PLAIN) {
            for (Map.Entry<String, List<String>> v : variants.entrySet()) {
                jobs.add(pool.submit(() -> {
                    List<String> rows = new ArrayList<>();
                    Classifier c = withoutColumns(m, train, v.getValue());
                    EvalResult cv = Evaluator.crossValidate(m.name(), c, train, Evaluator.DEFAULT_FOLDS);
                    rows.add(v.getKey() + "," + cv.toCsvRow());
                    log("C1 %s %s cv10 ROC-AUC %.4f", m, v.getKey(), cv.rocAuc);
                    if (!v.getValue().isEmpty()) {
                        Classifier d = withoutColumns(m, cleaned, v.getValue());
                        Path tmp = Files.createTempDirectory("planc");
                        for (EvalResult r : DriftExperiment.run(cleaned, m.name(), d, tmp)) {
                            rows.add(v.getKey() + "," + r.toCsvRow());
                            log("C1 %s %s %s ROC-AUC %.4f", m, v.getKey(), r.setting, r.rocAuc);
                        }
                    }
                    return rows;
                }));
            }
        }
        csv.println("variant," + EvalResult.CSV_HEADER);
        for (Future<List<String>> f : jobs) {
            for (String r : f.get()) {
                csv.println(r);
            }
        }
        pool.shutdown();
    }

    // ── C2 ──────────────────────────────────────────────────────────────────────────────────────

    static Instances shuffledLabels(Instances data, long seed) {
        Instances out = new Instances(data);
        int c = out.classIndex();
        List<Double> labels = new ArrayList<>();
        for (int i = 0; i < out.numInstances(); i++) {
            labels.add(out.instance(i).value(c));
        }
        Collections.shuffle(labels, new Random(seed));
        for (int i = 0; i < out.numInstances(); i++) {
            out.instance(i).setValue(c, labels.get(i));
        }
        return out;
    }

    static void nullTest(Path trainFile, int threads) throws Exception {
        Instances train = DataLoader.loadArff(trainFile);
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, threads));
        List<Future<String>> jobs = new ArrayList<>();
        for (long seed = 1; seed <= 5; seed++) {
            Instances shuffled = shuffledLabels(train, seed);
            for (ModelName m : PLAIN) {
                final long s = seed;
                jobs.add(pool.submit(() -> {
                    EvalResult r = Evaluator.crossValidate(m.name(), ModelFactory.create(m, shuffled), shuffled,
                            Evaluator.DEFAULT_FOLDS);
                    log("C2 %s shuffle seed %d ROC-AUC %.4f", m, s, r.rocAuc);
                    return s + "," + r.toCsvRow();
                }));
            }
        }
        csv.println("shuffle_seed," + EvalResult.CSV_HEADER);
        for (Future<String> f : jobs) {
            csv.println(f.get());
        }
        pool.shutdown();
    }

    // ── C3 ──────────────────────────────────────────────────────────────────────────────────────

    static void timing(Path trainFile, Path testFile) throws Exception {
        Instances train = DataLoader.loadArff(trainFile);
        Instances test = DataLoader.loadArff(testFile);
        csv.println("model,repeat,train_rows,test_rows,build_ms,predict_ms,predict_us_per_row");
        for (ModelName m : ModelName.values()) {
            Classifier proto = ModelFactory.create(m, train);
            for (int rep = 0; rep <= 5; rep++) {   // rep 0 = warm-up, not used in the median
                Classifier c = AbstractClassifier.makeCopy(proto);
                System.gc();
                double build = Evaluator.timeBuild(c, train) / 1e6;
                double predict = Evaluator.timePredict(c, test) / 1e6;
                csv.printf(Locale.ROOT, "%s,%s,%d,%d,%.2f,%.2f,%.3f%n", m, rep == 0 ? "warmup" : rep,
                        train.numInstances(), test.numInstances(), build, predict, predict * 1000 / test.numInstances());
                log("C3 %s %s build %.0f ms, predict %.1f ms", m, rep == 0 ? "warm-up" : "repeat " + rep, build, predict);
            }
        }
    }

    // ── C4 ──────────────────────────────────────────────────────────────────────────────────────

    static final List<String> TIME_COLUMNS = List.of("build_ms", "predict_ms");

    /** Returns 0 if every non-time value matches, 1 otherwise. */
    static int compare(Path reference, Path fresh) throws IOException {
        int problems = 0;
        List<Path> files;
        try (var s = Files.list(reference)) {
            files = s.filter(p -> p.toString().endsWith(".csv")).sorted().collect(Collectors.toList());
        }
        if (files.isEmpty()) {
            System.out.println("No reference CSV files in " + reference);
            return 1;
        }
        for (Path ref : files) {
            Path neu = fresh.resolve(ref.getFileName());
            if (!Files.exists(neu)) {
                System.out.println("MISSING  " + ref.getFileName() + " (not in " + fresh + ")");
                problems++;
                continue;
            }
            List<String> a = lines(ref), b = lines(neu);
            String diff = compareCsv(a, b);
            System.out.println((diff == null ? "SAME     " : "DIFFERENT") + " " + ref.getFileName()
                    + (diff == null ? "" : ": " + diff));
            problems += diff == null ? 0 : 1;
        }
        System.out.println(problems == 0
                ? "OK: every metric is identical to the freeze (only times may differ)."
                : "NOT OK: " + problems + " file(s) differ - send these lines to Claude.");
        return problems == 0 ? 0 : 1;
    }

    static List<String> lines(Path p) throws IOException {
        return Files.readAllLines(p, StandardCharsets.UTF_8).stream().map(String::strip)
                .filter(l -> !l.isEmpty()).collect(Collectors.toList());
    }

    /** null if equal apart from time columns; otherwise a short description of the first difference. */
    static String compareCsv(List<String> a, List<String> b) {
        if (!a.get(0).equals(b.get(0))) {
            return "header differs";
        }
        String[] head = a.get(0).split(",");
        Map<String, String> rowsB = new LinkedHashMap<>();
        for (String l : b.subList(1, b.size())) {
            rowsB.put(key(l), l);
        }
        if (a.size() != b.size()) {
            return (a.size() - 1) + " rows vs " + (b.size() - 1);
        }
        for (String l : a.subList(1, a.size())) {
            String other = rowsB.get(key(l));
            if (other == null) {
                return "row " + key(l) + " missing";
            }
            String[] x = l.split(","), y = other.split(",");
            for (int i = 0; i < head.length; i++) {
                if (!TIME_COLUMNS.contains(head[i]) && !x[i].equals(y[i])) {
                    return key(l) + " " + head[i] + ": " + x[i] + " vs " + y[i];
                }
            }
        }
        return null;
    }

    static String key(String line) {
        String[] f = line.split(",");
        return f.length > 1 ? f[0] + "," + f[1] : f[0];
    }

    static synchronized void log(String fmt, Object... args) {
        System.err.println(String.format(Locale.ROOT, fmt, args));
    }

    static {
        // Weka's optional native maths library logs harmless warnings; keep stderr readable.
        java.util.logging.Logger.getLogger("com.github.fommil").setLevel(java.util.logging.Level.SEVERE);
    }
}
