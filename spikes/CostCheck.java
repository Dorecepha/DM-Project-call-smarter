import java.util.*; import java.util.concurrent.*;
import weka.classifiers.*; import weka.classifiers.meta.CostSensitiveClassifier; import weka.classifiers.trees.RandomForest;
import weka.core.*; import weka.core.converters.ConverterUtils.DataSource;
/**
 * M2 check for decisions.md #15 (Tin, 2026-11-26). Not graded code, not in the submission.
 * Run from the repo root (about 20 min on 7 threads):
 * <pre>
 * java -Xmx7g -cp code/target/bankmining.jar spikes/CostCheck.java code/data/processed/train.arff 7 &gt; eda/m2_cost_check.csv
 * </pre>
 * cost_per_client = (wasted calls x 1 + missed subscribers x ratio) / clients, averaged over the 100 folds.
 *
 * <p>#15: CostSensitiveClassifier reweighting vs minimizeExpectedCost on RandomForest -M 100, 10x10 CV (Experimenter folds). */
public class CostCheck {
  static Instances data; static int yes, no;
  static CostMatrix cm(double r) { CostMatrix m = new CostMatrix(2); m.setCell(yes, no, r); m.setCell(no, yes, 1.0); return m; }
  static Classifier rf() throws Exception { RandomForest f = new RandomForest(); f.setOptions(Utils.splitOptions("-M 100")); return f; }
  static double[] run(Classifier proto, double evalRatio) throws Exception {
    double[] s = new double[8]; // roc prc prec rec f1 acc cost@ratio cost@5
    for (int run = 1; run <= 10; run++) {
      Instances d = new Instances(data); Random rnd = new Random(run); d.randomize(rnd); d.stratify(10);
      for (int f = 0; f < 10; f++) {
        Instances tr = d.trainCV(10, f, rnd), te = d.testCV(10, f);
        Classifier c = AbstractClassifier.makeCopy(proto); c.buildClassifier(tr);
        Evaluation e = new Evaluation(tr); e.evaluateModel(c, te);
        double[][] m = e.confusionMatrix(); double fn = m[yes][no], fp = m[no][yes], n = te.numInstances();
        s[0]+=e.areaUnderROC(yes); s[1]+=e.areaUnderPRC(yes); s[2]+=e.precision(yes); s[3]+=e.recall(yes); s[4]+=e.fMeasure(yes); s[5]+=e.pctCorrect();
        s[6]+=(fp + evalRatio*fn)/n; s[7]+=(fp + 5*fn)/n;
      }
    }
    for (int i = 0; i < s.length; i++) s[i] /= 100; return s;
  }
  public static void main(String[] a) throws Exception {
    data = DataSource.read(a[0]); data.setClass(data.attribute("y"));
    yes = data.classAttribute().indexOfValue("yes"); no = data.classAttribute().indexOfValue("no");
    LinkedHashMap<String, Callable<double[]>> jobs = new LinkedHashMap<>();
    jobs.put("RF -M100 (no costs),1", () -> run(rf(), 1));
    for (double r : new double[]{1, 2, 5, 10}) for (boolean thr : new boolean[]{false, true}) {
      CostSensitiveClassifier c = new CostSensitiveClassifier(); c.setClassifier(rf()); c.setCostMatrix(cm(r)); c.setMinimizeExpectedCost(thr);
      jobs.put((thr ? "threshold" : "reweight") + "," + (int) r, () -> run(c, r));
    }
    ExecutorService ex = Executors.newFixedThreadPool(Integer.parseInt(a[1]));
    LinkedHashMap<String, Future<double[]>> fut = new LinkedHashMap<>();
    for (var j : jobs.entrySet()) fut.put(j.getKey(), ex.submit(j.getValue()));
    System.out.println("method,ratio,roc,prc,prec_yes,rec_yes,f1_yes,acc,cost_per_client_at_ratio,cost_per_client_at_5");
    for (var f : fut.entrySet()) { double[] s = f.getValue().get(); StringBuilder b = new StringBuilder(f.getKey());
      for (double v : s) b.append(String.format(Locale.ROOT, ",%.4f", v)); System.out.println(b); }
    ex.shutdown();
  }
}
