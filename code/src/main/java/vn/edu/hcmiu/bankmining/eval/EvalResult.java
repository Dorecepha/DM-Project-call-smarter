package vn.edu.hcmiu.bankmining.eval;

import java.util.Locale;

public class EvalResult {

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

    public String toCsvRow() {
        return String.format(Locale.ROOT,
            "%s,%s,%d,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f",
            model, setting, rows, accuracy, 
            precisionYes, recallYes, f1Yes, rocAuc, prAuc,
            buildMs, predictMs);
    }
}
