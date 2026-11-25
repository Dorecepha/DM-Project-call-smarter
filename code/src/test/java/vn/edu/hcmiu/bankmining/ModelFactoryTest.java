package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.model.CostConfig;
import vn.edu.hcmiu.bankmining.model.ModelFactory;
import vn.edu.hcmiu.bankmining.model.ModelName;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.classifiers.Classifier;
import weka.classifiers.CostMatrix;
import weka.core.Instances;

class ModelFactoryTest {

    private static Instances small;

    @BeforeAll
    static void loadSmallStratifiedSubset() throws Exception {
        Instances raw = DataLoader.loadCsv(PathUtil.requireFile("data/raw/bank-additional-full.csv"));
        raw.randomize(new Random(Config.SEED));
        raw.stratify(20);
        small = raw.testCV(20, 0);   // ~2,060 rows, same class balance
    }

    @Test
    void everyModelNameBuildsAndGivesProbabilities() throws Exception {
        for (ModelName name : ModelName.values()) {
            Classifier model = ModelFactory.create(name, small);
            model.buildClassifier(small);
            double[] dist = model.distributionForInstance(small.instance(0));
            assertEquals(2, dist.length, name.toString());
            assertEquals(1.0, dist[0] + dist[1], 1e-9, name + ": probabilities must sum to 1");
        }
    }

    @Test
    void costMatrixChargesMissedSubscribersMoreThanWastedCalls() throws Exception {
        int yes = DataLoader.positiveClassIndex(small);
        int no = 1 - yes;
        CostMatrix m = CostConfig.costMatrix(small);

        assertEquals(CostConfig.MISSED_SUBSCRIBER, m.getElement(yes, no), 1e-12);   // actual yes, predicted no
        assertEquals(CostConfig.WASTED_CALL, m.getElement(no, yes), 1e-12);         // actual no, predicted yes
        assertEquals(0.0, m.getElement(yes, yes), 1e-12);
        assertEquals(0.0, m.getElement(no, no), 1e-12);
    }

    @Test
    void costSensitiveModelPredictsYesMoreOftenThanThePlainForest() throws Exception {
        Classifier plain = ModelFactory.create(ModelName.RANDOMFOREST, small);
        Classifier costly = ModelFactory.create(ModelName.COSTSENSITIVE, small);
        plain.buildClassifier(small);
        costly.buildClassifier(small);

        int yes = DataLoader.positiveClassIndex(small);
        int plainYes = 0;
        int costlyYes = 0;
        for (int i = 0; i < small.numInstances(); i++) {
            plainYes += (int) plain.classifyInstance(small.instance(i)) == yes ? 1 : 0;
            costlyYes += (int) costly.classifyInstance(small.instance(i)) == yes ? 1 : 0;
        }
        assertTrue(costlyYes > plainYes,
                "a missed subscriber costs more, so the model should call more clients: "
                        + costlyYes + " vs " + plainYes);
    }
}
