package vn.edu.hcmiu.bankmining.eval;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import vn.edu.hcmiu.bankmining.Config;
import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.model.ModelIO;
import vn.edu.hcmiu.bankmining.util.CsvFiles;
import weka.classifiers.Classifier;
import weka.classifiers.misc.InputMappedClassifier;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.Utils;

/**
 * Scores new data with a saved model file (the {@code predict} command): no training happens here.
 *
 * <p>If the file's header (attribute order, nominal value order) differs from the header the model
 * was trained on, the model is wrapped in Weka's {@link InputMappedClassifier}, which matches
 * attributes and nominal values by NAME. A nominal value the model never saw becomes a missing
 * value, and Weka prints a mapping report so the mismatch is visible. When the headers are equal
 * (the normal case) the model is used as it is, so its predictions are exactly those of
 * {@code evaluate}.
 */
public final class Predictor {

    /** Columns of {@code predictions_<MODEL>.csv}. */
    public static final String HEADER = "row,p_yes,predicted,actual_y";

    private Predictor() {
    }

    /** Predictions for every row of a file, in file order. */
    public static final class Result {
        /** Predicted probability of "yes" for each row. */
        public final double[] pYes;
        /** Predicted class (the most probable one, i.e. the 0.5 cut-off for two classes). */
        public final String[] predicted;
        /** True class from the file, "?" where missing; {@code null} if the file has no {@code y} column. */
        public final String[] actual;
        /** True if the file's header differed from the model's and columns were mapped by name. */
        public final boolean mapped;

        Result(double[] pYes, String[] predicted, String[] actual, boolean mapped) {
            this.pYes = pYes;
            this.predicted = predicted;
            this.actual = actual;
            this.mapped = mapped;
        }
    }

    /**
     * Scores every row of {@code data} with a loaded model file.
     *
     * @throws IllegalArgumentException if the model file has no training header and the data's
     *         header cannot be used in its place
     */
    public static Result predict(ModelIO.Loaded loaded, Instances data) throws Exception {
        Instances modelHeader = loaded.header;
        if (modelHeader == null) {
            // Model file from before headers were saved: the data must be in the training layout.
            if (data.classIndex() < 0) {
                throw new IllegalArgumentException("This model file has no training header, so the file to score"
                        + " must have the same columns as train.arff, including y. Re-run 'train' to get a"
                        + " model file with a header.");
            }
            modelHeader = new Instances(data, 0);
        }
        int yes = DataLoader.positiveClassIndex(modelHeader);

        Classifier scorer = loaded.model;
        boolean mapped = !modelHeader.equalHeaders(data);
        if (mapped) {
            System.out.println("The file's header differs from the model's training header ("
                    + modelHeader.equalHeadersMsg(data) + "); matching columns and values by name.");
            InputMappedClassifier imc = new InputMappedClassifier();
            imc.setClassifier(loaded.model);
            imc.setModelHeader(modelHeader);
            imc.setSuppressMappingReport(false);
            scorer = imc;
        }

        int n = data.numInstances();
        double[] pYes = new double[n];
        String[] predicted = new String[n];
        String[] actual = data.classIndex() >= 0 ? new String[n] : null;
        for (int i = 0; i < n; i++) {
            Instance row = data.instance(i);
            double[] dist = scorer.distributionForInstance(row);
            pYes[i] = dist[yes];
            predicted[i] = modelHeader.classAttribute().value(Utils.maxIndex(dist));
            if (actual != null) {
                actual[i] = row.classIsMissing() ? "?" : row.stringValue(row.classIndex());
            }
        }
        return new Result(pYes, predicted, actual, mapped);
    }

    /** Writes {@code <outDir>/predictions_<MODEL>.csv}; returns the file written. */
    public static Path write(String modelName, Result r, Path outDir) throws Exception {
        List<String> rows = new ArrayList<>(r.pYes.length);
        for (int i = 0; i < r.pYes.length; i++) {
            rows.add(String.format(Locale.ROOT, "%d,%.6f,%s,%s",
                    i + 1, r.pYes[i], r.predicted[i], r.actual == null ? "" : r.actual[i]));
        }
        Path file = outDir.resolve("predictions_" + modelName + ".csv");
        CsvFiles.write(file, HEADER, rows);
        return file;
    }

    /** Counts used for the console summary when the true answers are known. */
    public static int[] confusion(Result r) {
        int tp = 0, fp = 0, fn = 0, tn = 0;
        if (r.actual != null) {
            for (int i = 0; i < r.pYes.length; i++) {
                if (r.actual[i].equals("?")) {
                    continue;
                }
                boolean act = r.actual[i].equals(Config.POSITIVE_CLASS);
                boolean pred = r.predicted[i].equals(Config.POSITIVE_CLASS);
                if (act && pred) tp++;
                else if (!act && pred) fp++;
                else if (act) fn++;
                else tn++;
            }
        }
        return new int[] {tp, fp, fn, tn};
    }
}
