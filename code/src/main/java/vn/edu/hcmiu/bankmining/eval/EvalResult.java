package vn.edu.hcmiu.bankmining.eval;

import java.util.Locale;

/**
 * One row of {@code output/results.csv}: the scores of one model in one setting.
 *
 * <p>Units, so the report tables and charts read the file correctly:
 * <ul>
 *   <li>{@code setting}: {@code cv10} (10-fold CV on the train file) or {@code test} (trained on
 *       the whole train file, scored on the test file);</li>
 *   <li>{@code rows}: rows that were scored (the train file for {@code cv10}, the test file for
 *       {@code test});</li>
 *   <li>{@code accuracy}: a <b>percentage</b> (0&ndash;100), as Weka prints it;</li>
 *   <li>{@code precision_yes} &hellip; {@code pr_auc}: fractions (0&ndash;1) for the class
 *       "yes". {@code NaN} means undefined, e.g. ZeroR never predicts "yes", so its precision
 *       and F1 have no value;</li>
 *   <li>{@code build_ms}, {@code predict_ms}: milliseconds. For {@code cv10} the mean per fold;
 *       for {@code test} the time to build on the whole train file and to predict the whole
 *       test file.</li>
 * </ul>
 */
public final class EvalResult {

    public static final String CSV_HEADER =
        "model,setting,rows,accuracy,precision_yes,recall_yes,f1_yes,roc_auc,pr_auc,build_ms,predict_ms";
    public final String model;
    public final String setting;
    public final int rows;
    public final double accuracy;
    public final double precisionYes; 
    public final double recallYes;
    public final double f1Yes;
    public final double rocAuc;
    public final double prAuc;
    public final double buildMs;
    public final double predictMs;
    public final String confusionMatrix;

    public EvalResult(
            String model,
            String setting,
            int rows, 
            double accuracy,
            double precisionYes,
            double recallYes,
            double f1Yes,
            double rocAuc,
            double prAuc,
            double buildMs,
            double predictMs,
            String confusionMatrix){
        this.model = model;
        this.setting = setting;
        this.rows = rows;
        this.accuracy = accuracy;
        this.precisionYes = precisionYes;
        this.recallYes = recallYes;
        this.f1Yes = f1Yes;
        this.rocAuc = rocAuc;
        this.prAuc = prAuc;
        this.buildMs = buildMs;
        this.predictMs = predictMs;
        this.confusionMatrix = confusionMatrix;
    }

    /** Three lines for the console: name, the metrics, the times and the confusion matrix. */
    public String summary() {
        return String.format(Locale.ROOT,
                "=== %s (%s, %,d rows) ===%n"
                + "accuracy %.2f%% | P(yes) %.4f | R(yes) %.4f | F1(yes) %.4f | ROC-AUC %.4f | PR-AUC %.4f%n"
                + "build %.2f ms | predict %.2f ms%n%s",
                model, setting, rows, accuracy, precisionYes, recallYes, f1Yes, rocAuc, prAuc,
                buildMs, predictMs, confusionMatrix);
    }

    public String toCsvRow() {
        return String.format(Locale.ROOT,
            "%s,%s,%d,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f",
            model, setting, rows, accuracy, 
            precisionYes, recallYes, f1Yes, rocAuc, prAuc,
            buildMs, predictMs);
    }
}
