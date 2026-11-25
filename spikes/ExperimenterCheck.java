import java.nio.file.*; import java.util.*; import java.util.concurrent.*;
import weka.classifiers.*; import weka.classifiers.trees.*; import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.functions.Logistic; import weka.classifiers.rules.ZeroR; import weka.core.*;
import weka.core.converters.ConverterUtils.DataSource;
/**
 * M2 check (Tin, 2026-11-26): re-runs Nhu's U2 J48 grid and U3 screening without the GUI, plus the
 * J48 options the U2 card listed but the run skipped (-C 0.1 / 0.5) and the unpruned tree (-U).
 * Not graded code and not in the submission. Results: eda/m2_experimenter_check.csv.
 *
 * <p>Run from the repo root after building the jar (about 25 min on 6 threads):
 * <pre>
 * java -Xmx6g -cp code/target/bankmining.jar spikes/ExperimenterCheck.java code/data/processed/train.arff 6 &gt; eda/m2_experimenter_check.csv
 * java -Xmx7g -cp code/target/bankmining.jar spikes/ExperimenterCheck.java code/data/processed/train.arff 7 step3 &gt; eda/m2_step3_check.csv
 * </pre>
 * The {@code step3} mode compares the Step 3 candidates against the best J48 ({@code -U -M 50}) instead.
 * Columns: mean and sd over the 100 folds, and "v" / "*" = significantly better / worse than
 * the base (J48 -C 0.25 -M 2, or J48 -U -M 50 in step3 mode; two-tailed, alpha 0.05).
 *
 * <p>Re-implements Weka Experimenter: CrossValidationResultProducer (10 runs x 10 folds, Random(run))
 *  + ClassifierSplitEvaluator (class for IR = yes) + PairedCorrectedTTester (alpha 0.05, base J48). */
public class ExperimenterCheck {
  static final String[] M = {"roc","prc","prec","rec","f1","acc","leaves"};
  static Instances data; static int yes;
  static double[][] run(String name, Classifier proto) throws Exception {
    double[][] v = new double[M.length][100];
    for (int run = 1; run <= 10; run++) {
      Instances d = new Instances(data); Random rnd = new Random(run); d.randomize(rnd); d.stratify(10);
      for (int f = 0; f < 10; f++) {
        Instances tr = d.trainCV(10, f, rnd), te = d.testCV(10, f);
        Classifier c = AbstractClassifier.makeCopy(proto); c.buildClassifier(tr);
        Evaluation e = new Evaluation(tr); e.evaluateModel(c, te);
        int k = (run - 1) * 10 + f;
        v[0][k]=e.areaUnderROC(yes); v[1][k]=e.areaUnderPRC(yes); v[2][k]=e.precision(yes); v[3][k]=e.recall(yes);
        v[4][k]=e.fMeasure(yes); v[5][k]=e.pctCorrect(); v[6][k]= c instanceof J48 ? ((J48) c).measureNumLeaves() : Double.NaN;
      }
    }
    System.err.println("done " + name); return v;
  }
  static String sig(double[] a, double[] b) { // a = model, b = base; corrected t-test, df 99
    int n = a.length; double[] d = new double[n]; double m = 0;
    for (int i = 0; i < n; i++) { d[i] = a[i] - b[i]; m += d[i]; } m /= n;
    double var = 0; for (double x : d) var += (x - m) * (x - m); var /= (n - 1);
    if (Double.isNaN(m)) return "";
    if (var == 0) return m == 0 ? "" : (m > 0 ? "v" : "*");
    double t = m / Math.sqrt((1.0 / n + 1.0 / 9.0) * var);
    double tcrit = 1.984217; // two-tailed 0.05, df 99
    return t > tcrit ? "v" : (t < -tcrit ? "*" : "");
  }
  static double mean(double[] a){double s=0;for(double x:a)s+=x;return s/a.length;}
  static double sd(double[] a){double m=mean(a),s=0;for(double x:a)s+=(x-m)*(x-m);return Math.sqrt(s/(a.length-1));}
  static J48 j48(float c, int m){J48 t=new J48();t.setConfidenceFactor(c);t.setMinNumObj(m);return t;}
  public static void main(String[] a) throws Exception {
    data = DataSource.read(a[0]); data.setClass(data.attribute("y")); yes = data.classAttribute().indexOfValue("yes");
    LinkedHashMap<String, Classifier> cfg = new LinkedHashMap<>();
    String baseName = "J48 -C0.25 -M2";
    if (a.length > 2 && a[2].equals("step3")) {
      baseName = "J48 -U -M50";
      J48 b = new J48(); b.setUnpruned(true); b.setMinNumObj(50); cfg.put(baseName, b);
      for (int m : new int[]{100,200}) { J48 u = new J48(); u.setUnpruned(true); u.setMinNumObj(m); cfg.put("J48 -U -M"+m, u); }
      cfg.put("J48 -C0.5 -M100", j48(0.5f,100));
      cfg.put("J48 -C0.25 -M50", j48(0.25f,50));
      cfg.put("Logistic", new Logistic());
      cfg.put("RandomForest", new RandomForest());
      for (String o : new String[]{"-M 25","-M 50","-M 100"}) { RandomForest r = new RandomForest(); r.setOptions(Utils.splitOptions(o)); cfg.put("RandomForest "+o, r); }
    } else {
    cfg.put("J48 -C0.25 -M2", j48(0.25f,2));                                     // U2 grid (Nhu)
    for (int m : new int[]{5,10,25,50,100}) cfg.put("J48 -C0.25 -M"+m, j48(0.25f,m));
    for (float c : new float[]{0.1f,0.5f}) for (int m : new int[]{2,50}) cfg.put("J48 -C"+c+" -M"+m, j48(c,m));
    for (int m : new int[]{10,25,100,200}) cfg.put("J48 -C0.5 -M"+m, j48(0.5f,m));   // extension
    for (int m : new int[]{25,50,100,200}) { J48 u = new J48(); u.setUnpruned(true); u.setMinNumObj(m); cfg.put("J48 -U -M"+m, u); }
    cfg.put("ZeroR", new ZeroR()); cfg.put("NaiveBayes", new NaiveBayes()); cfg.put("Logistic", new Logistic());   // U3 screening
    cfg.put("RandomForest", new RandomForest());
    }
    ExecutorService ex = Executors.newFixedThreadPool(Integer.parseInt(a[1]));
    LinkedHashMap<String, Future<double[][]>> fut = new LinkedHashMap<>();
    for (var e : cfg.entrySet()) fut.put(e.getKey(), ex.submit(() -> run(e.getKey(), e.getValue())));
    LinkedHashMap<String, double[][]> res = new LinkedHashMap<>(); for (var e : fut.entrySet()) res.put(e.getKey(), e.getValue().get());
    ex.shutdown();
    double[][] base = res.get(baseName);
    System.out.println("model,"+String.join(",", Arrays.stream(M).map(x->x+"_mean,"+x+"_sd,"+x+"_sig").toArray(String[]::new)));
    for (var e : res.entrySet()) { StringBuilder sb = new StringBuilder(e.getKey());
      for (int i = 0; i < M.length; i++) sb.append(String.format(Locale.ROOT, ",%.4f,%.4f,%s", mean(e.getValue()[i]), sd(e.getValue()[i]), sig(e.getValue()[i], base[i])));
      System.out.println(sb); }
  }
}
