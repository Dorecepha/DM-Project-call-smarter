import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Strong-PC experiment E1 (docs/finish-plan.md): <b>nested cross-validation</b>, the honest
 * estimate for a model whose options were chosen by CV. Not graded code, not in the submission.
 *
 * <p>Why: decisions.md #13 and #14 picked the J48 and RandomForest options by comparing many
 * settings on the same 10-fold CV, so the best CV score is slightly optimistic. Here the choice is
 * made again <i>inside</i> every outer fold, using only that fold's training rows (inner 10-fold
 * CV, best ROC-AUC of "yes"), and the chosen setting is then scored once on the outer fold's test
 * rows, which played no part in the choice. The mean over the 10 outer folds is the honest number;
 * the gap to the plain CV score of the fixed choice is the optimism.
 *
 * <p>Run from the repo root after {@code cd code && mvnw -q package} and {@code preprocess}:
 * <pre>
 * java -Xmx12g -cp code/target/bankmining.jar spikes/NestedCv.java code/data/processed/train.arff 16 &gt; eda/m3_nested_cv.csv
 * </pre>
 * Arguments: data file, number of threads, optional {@code sample=K} (keep 1/K of the rows,
 * stratified, for a quick smoke test). Work: 10 outer x 10 inner folds x 12 settings, about
 * 1,300 model builds (RandomForest dominates). Roughly 30&ndash;60 min on 16 threads.
 */
public class NestedCv {

    static Instances data;
    static int yes;

    /** The settings each family may choose from (the same grids as decisions.md #13, #14). */
    static Map<String, Classifier> grid(String family) throws Exception {
        Map<String, Classifier> g = new LinkedHashMap<>();
        if (family.equals("J48")) {
            for (String o : new String[]{"-C 0.25 -M 50", "-C 0.5 -M 25", "-C 0.5 -M 100",
                    "-U -M 25", "-U -M 50", "-U -M 100", "-U -M 200"}) {
                J48 t = new J48();
                t.setOptions(Utils.splitOptions(o));
                g.put(o, t);
            }
        } else {
            for (String o : new String[]{"-M 1", "-M 25", "-M 50", "-M 100", "-M 200"}) {
                RandomForest f = new RandomForest();
                f.setOptions(Utils.splitOptions(o + " -S 1"));
                g.put(o, f);
            }
        }
        return g;
    }

    /** ROC-AUC of "yes" from 10-fold CV of {@code proto} on {@code d} (seed 1). */
    static double innerRoc(Classifier proto, Instances d) throws Exception {
        Evaluation e = new Evaluation(d);
        e.crossValidateModel(AbstractClassifier.makeCopy(proto), d, 10, new Random(1));
        return e.areaUnderROC(yes);
    }

    /** One outer fold of one family: choose inside, score outside. */
    static String outerFold(String family, int fold) throws Exception {
        Instances d = new Instances(data);
        Random rnd = new Random(1);
        d.randomize(rnd);
        d.stratify(10);
        Instances train = d.trainCV(10, fold, rnd);
        Instances test = d.testCV(10, fold);

        String best = null;
        double bestRoc = -1;
        StringBuilder inner = new StringBuilder();
        for (Map.Entry<String, Classifier> s : grid(family).entrySet()) {
            double roc = innerRoc(s.getValue(), train);
            inner.append(String.format(Locale.ROOT, "%s=%.4f;", s.getKey(), roc));
            if (roc > bestRoc) {
                bestRoc = roc;
                best = s.getKey();
            }
        }
        Classifier chosen = AbstractClassifier.makeCopy(grid(family).get(best));
        chosen.buildClassifier(train);
        Evaluation e = new Evaluation(train);
        e.evaluateModel(chosen, test);
        System.err.println("done " + family + " outer fold " + fold + " -> " + best);
        return String.format(Locale.ROOT, "%s,%d,%s,%.4f,%.4f,%.4f,%.4f,%s",
                family, fold, best, bestRoc, e.areaUnderROC(yes), e.areaUnderPRC(yes),
                e.recall(yes), inner);
    }

    public static void main(String[] a) throws Exception {
        data = DataSource.read(a[0]);
        data.setClass(data.attribute("y"));
        yes = data.classAttribute().indexOfValue("yes");
        if (a.length > 2 && a[2].startsWith("sample=")) {
            int k = Integer.parseInt(a[2].substring(7));
            data.randomize(new Random(1));
            data.stratify(k);
            data = data.testCV(k, 0);
        }
        ExecutorService ex = Executors.newFixedThreadPool(Integer.parseInt(a[1]));
        List<Future<String>> jobs = new ArrayList<>();
        for (String family : new String[]{"J48", "RandomForest"}) {
            for (int f = 0; f < 10; f++) {
                final int fold = f;
                jobs.add(ex.submit(() -> outerFold(family, fold)));
            }
        }
        System.out.println("family,outer_fold,chosen,inner_roc,outer_roc,outer_prc,outer_recall_yes,inner_scores");
        for (Future<String> j : jobs) {
            System.out.println(j.get());
        }
        ex.shutdown();
    }
}
