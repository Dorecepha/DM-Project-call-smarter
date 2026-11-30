package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.eval.Evaluator;
import vn.edu.hcmiu.bankmining.eval.HoldoutResult;
import vn.edu.hcmiu.bankmining.eval.Predictor;
import vn.edu.hcmiu.bankmining.model.ModelFactory;
import vn.edu.hcmiu.bankmining.model.ModelIO;
import vn.edu.hcmiu.bankmining.model.ModelName;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.Reorder;

class ModelIOTest {

    private static Instances train;
    private static Instances test;

    @BeforeAll
    static void loadCleanedSplit() throws Exception {
        Instances all = DataLoader.loadCsv(PathUtil.requireFile("data/raw/bank-additional-full.csv"));
        Instances clean = Preprocessor.applyCleaningRules(new Instances(all, 0, 4000));
        Preprocessor.Split s = Preprocessor.split(clean, 0.25, Config.SEED);
        train = s.train;
        test = s.test;
    }

    @Test
    void savedModelFileIsNamedAfterModelAndLoadsBackWithHeader(@TempDir Path dir) throws Exception {
        Classifier model = ModelFactory.create(ModelName.DECISIONTREE, train);
        model.buildClassifier(train);
        Path file = ModelIO.save(model, train, dir, ModelName.DECISIONTREE);

        assertEquals("DECISIONTREE", file.getFileName().toString());
        assertTrue(Files.size(file) > 0);

        ModelIO.Loaded loaded = ModelIO.load(dir, ModelName.DECISIONTREE);
        assertNotNull(loaded.header);
        assertEquals(0, loaded.header.numInstances());
        assertTrue(loaded.header.equalHeaders(train));
        for (int i = 0; i < 50; i++) {
            assertArrayEquals(model.distributionForInstance(train.instance(i)),
                    loaded.model.distributionForInstance(train.instance(i)), 1e-12);
        }
    }

    /** A1 done-when: train, save, load, and get the same p_yes for every row as evaluate. */
    @Test
    void predictFromSavedFileMatchesInMemoryEvaluation(@TempDir Path dir) throws Exception {
        for (ModelName name : ModelName.values()) {
            HoldoutResult inMemory = Evaluator.evaluateOnTest(name.name(),
                    ModelFactory.create(name, train), train, test);
            ModelIO.save(inMemory.model, train, dir, name);

            Predictor.Result r = Predictor.predict(ModelIO.load(dir, name), test);
            assertFalse(r.mapped);
            assertArrayEquals(inMemory.pYes, r.pYes, 0.0, name + ": p_yes differs");
            assertEquals(test.numInstances(), r.actual.length);
        }
    }

    /** A file whose columns and nominal values come in another order is mapped by name. */
    @Test
    void predictMapsReorderedColumnsAndValues(@TempDir Path dir) throws Exception {
        Classifier model = ModelFactory.create(ModelName.DECISIONTREE, train);
        model.buildClassifier(train);
        ModelIO.save(model, train, dir, ModelName.DECISIONTREE);
        double[] expected = Predictor.predict(ModelIO.load(dir, ModelName.DECISIONTREE), test).pYes;

        Instances shuffled = reverseNominalValues(reverseColumns(test));
        assertFalse(shuffled.equalHeaders(test));

        Predictor.Result r = Predictor.predict(ModelIO.load(dir, ModelName.DECISIONTREE), shuffled);
        assertTrue(r.mapped);
        assertArrayEquals(expected, r.pYes, 0.0);
    }

    /** New clients have no answer yet: a file without y is scored, with no actual column. */
    @Test
    void predictWorksWithoutTheClassColumn(@TempDir Path dir) throws Exception {
        Classifier model = ModelFactory.create(ModelName.DECISIONTREE, train);
        model.buildClassifier(train);
        ModelIO.save(model, train, dir, ModelName.DECISIONTREE);
        double[] expected = Predictor.predict(ModelIO.load(dir, ModelName.DECISIONTREE), test).pYes;

        Remove dropY = new Remove();
        dropY.setAttributeIndicesArray(new int[] {test.classIndex()});
        dropY.setInputFormat(test);
        Instances noY = Filter.useFilter(test, dropY);
        noY.setClassIndex(-1);

        Predictor.Result r = Predictor.predict(ModelIO.load(dir, ModelName.DECISIONTREE), noY);
        assertNull(r.actual);
        assertArrayEquals(expected, r.pYes, 0.0);
    }

    /** Model files written before headers were saved (classifier only) still load. */
    @Test
    void oldModelFileWithoutHeaderStillLoads(@TempDir Path dir) throws Exception {
        Classifier model = ModelFactory.create(ModelName.DECISIONTREE, train);
        model.buildClassifier(train);
        Path file = dir.resolve("DECISIONTREE");
        SerializationHelper.write(file.toString(), model);

        ModelIO.Loaded loaded = ModelIO.load(file);
        assertNull(loaded.header);
        Predictor.Result r = Predictor.predict(loaded, test);
        assertEquals(test.numInstances(), r.pYes.length);
    }

    private static Instances reverseColumns(Instances d) throws Exception {
        Reorder r = new Reorder();
        r.setAttributeIndices("last-first");
        r.setInputFormat(d);
        Instances out = Filter.useFilter(d, r);
        out.setClass(out.attribute(Config.CLASS_ATTRIBUTE));
        return out;
    }

    /** Same rows, but every nominal attribute lists its values in reverse order. */
    private static Instances reverseNominalValues(Instances d) {
        ArrayList<Attribute> atts = new ArrayList<>();
        for (int a = 0; a < d.numAttributes(); a++) {
            Attribute old = d.attribute(a);
            if (old.isNominal()) {
                List<String> values = new ArrayList<>();
                for (int v = 0; v < old.numValues(); v++) {
                    values.add(old.value(v));
                }
                Collections.reverse(values);
                atts.add(new Attribute(old.name(), values));
            } else {
                atts.add(new Attribute(old.name()));
            }
        }
        Instances out = new Instances(d.relationName(), atts, d.numInstances());
        for (int i = 0; i < d.numInstances(); i++) {
            Instance src = d.instance(i);
            double[] vals = new double[d.numAttributes()];
            for (int a = 0; a < d.numAttributes(); a++) {
                if (src.isMissing(a)) {
                    vals[a] = weka.core.Utils.missingValue();
                } else if (d.attribute(a).isNominal()) {
                    vals[a] = out.attribute(a).indexOfValue(src.stringValue(a));
                } else {
                    vals[a] = src.value(a);
                }
            }
            out.add(new DenseInstance(1.0, vals));
        }
        out.setClass(out.attribute(d.classAttribute().name()));
        return out;
    }
}
