import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Random;

import vn.edu.hcmiu.bankmining.data.DataLoader;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Remove;

/**
 * M1 spike (Tin, reassigned from Nhu at the kick-off): 10-fold cross-validation of ZeroR and J48
 * through the Weka Java API, with build time and prediction time measured separately.
 *
 * <p>Not graded code and not part of the submission (it lives outside {@code code/}). It is the
 * pattern for {@code eval/Evaluator.java}, which Nhu implements in M2 (docs/plan.md, task U1).
 *
 * <p>Run from the repo root after building the jar ({@code cd code && mvnw.cmd -q package}):
 * <pre>
 * java -cp code/target/bankmining.jar spikes/CvSpike.java code/data/raw/bank-additional-full.csv
 * java -cp code/target/bankmining.jar spikes/CvSpike.java code/data/processed/train.arff
 * </pre>
 * Expected on the raw data (duration removed, seed 1): ZeroR 88.73% accuracy, ROC-AUC 0.500;
 * J48 ROC-AUC 0.698 (same as eda/m1_weka_check.csv, variant A).
 */
public class CvSpike {

    static final int SEED = 1;      // the graded code uses Config.SEED instead
    static final int FOLDS = 10;

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("Usage: java -cp code/target/bankmining.jar spikes/CvSpike.java <raw.csv | file.arff>");
            System.exit(2);
        }

        // 1. Load the data with the project's own DataLoader (raw ';' CSV or ARFF). It also tells Weka
        //    which attribute is the class, looked up BY NAME ("y"): "the last attribute" is a guess
        //    that breaks as soon as someone reorders columns.
        Path file = Paths.get(args[0]);
        Instances data = file.toString().toLowerCase().endsWith(".csv")
                ? DataLoader.loadCsv(file) : DataLoader.loadArff(file);

        // 2. duration is only known after the call (decisions.md #1), so it must never be an input.
        //    The raw ARFF still has it; Nhi's cleaned train.arff will not.
        if (data.attribute("duration") != null) {
            Remove remove = new Remove();
            remove.setAttributeIndices(String.valueOf(data.attribute("duration").index() + 1)); // 1-based!
            remove.setInputFormat(data);
            data = Filter.useFilter(data, remove);
            data.setClass(data.attribute("y"));    // filtering returns a new object: set the class again
        }
        int yes = data.classAttribute().indexOfValue("yes");   // index of the class we care about
        System.out.printf("%s: %,d rows, %d attributes, class 'y' (yes = value %d)%n%n",
                args[0], data.numInstances(), data.numAttributes(), yes);

        crossValidate("ZeroR (always 'no')", new ZeroR(), data, yes);
        crossValidate("J48 (Weka defaults -C 0.25 -M 2)", new J48(), data, yes);
    }

    /**
     * 10-fold CV written out by hand. Evaluation.crossValidateModel does exactly these steps
     * internally, but it does not time them; doing it by hand lets us time build and predict
     * separately for every fold (Step 4 asks for both).
     */
    static void crossValidate(String title, Classifier template, Instances data, int yes) throws Exception {
        Random rnd = new Random(SEED);
        Instances shuffled = new Instances(data);  // copy: never reorder the caller's data
        shuffled.randomize(rnd);                   // shuffle rows with the fixed seed
        shuffled.stratify(FOLDS);                  // so every fold has ~11.3% yes, like the whole file

        // ONE Evaluation collects the predictions of all 10 folds -> one confusion matrix, one ROC.
        Evaluation eval = new Evaluation(shuffled);
        long buildNanos = 0;
        long predictNanos = 0;
        for (int i = 0; i < FOLDS; i++) {
            Instances train = shuffled.trainCV(FOLDS, i, rnd);   // 9/10 of the rows
            Instances test = shuffled.testCV(FOLDS, i);          // the other 1/10
            eval.setPriors(train);                                // as crossValidateModel does

            // A fresh, untrained copy per fold: the model must never have seen this fold's test rows.
            Classifier model = AbstractClassifier.makeCopy(template);

            long t0 = System.nanoTime();
            model.buildClassifier(train);                         // build (training) time
            buildNanos += System.nanoTime() - t0;

            t0 = System.nanoTime();
            eval.evaluateModel(model, test);                      // prediction time (+ bookkeeping)
            predictNanos += System.nanoTime() - t0;
        }

        System.out.println("=== " + title + " - " + FOLDS + "-fold CV, seed " + SEED + " ===");
        System.out.printf("accuracy        %.2f%%%n", eval.pctCorrect());
        System.out.printf("precision (yes) %.3f%n", eval.precision(yes));
        System.out.printf("recall (yes)    %.3f   <- share of real subscribers the model finds%n", eval.recall(yes));
        System.out.printf("F1 (yes)        %.3f%n", eval.fMeasure(yes));
        System.out.printf("ROC-AUC (yes)   %.3f   <- ranking quality; 0.5 = random, 1 = perfect%n", eval.areaUnderROC(yes));
        System.out.printf("PR-AUC (yes)    %.3f   <- 0.113 (the yes-rate) = random%n", eval.areaUnderPRC(yes));
        System.out.printf("build time      %8.1f ms total, %7.1f ms per fold%n", buildNanos / 1e6, buildNanos / 1e6 / FOLDS);
        System.out.printf("predict time    %8.1f ms total, %7.1f ms per fold%n", predictNanos / 1e6, predictNanos / 1e6 / FOLDS);
        System.out.println(eval.toMatrixString("Confusion matrix (rows = actual, columns = predicted)"));

        // Check: Weka's one-line version must give the same numbers (same seed -> same folds).
        Evaluation check = new Evaluation(data);
        check.crossValidateModel(AbstractClassifier.makeCopy(template), data, FOLDS, new Random(SEED));
        System.out.printf("check: crossValidateModel ROC-AUC %.3f, accuracy %.2f%% (should equal the above)%n%n",
                check.areaUnderROC(yes), check.pctCorrect());
    }
}
