package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.model.ModelFactory;
import vn.edu.hcmiu.bankmining.model.ModelIO;
import vn.edu.hcmiu.bankmining.model.ModelName;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.classifiers.Classifier;
import weka.core.Instances;

class ModelIOTest {

    @Test
    void savedModelFileIsNamedAfterModelAndLoadsBack(@TempDir Path dir) throws Exception {
        Instances all = DataLoader.loadCsv(PathUtil.requireFile("data/raw/bank-additional-full.csv"));
        Instances small = new Instances(all, 0, 2000);

        Classifier model = ModelFactory.create(ModelName.DECISIONTREE, small);
        model.buildClassifier(small);
        Path file = ModelIO.save(model, dir, ModelName.DECISIONTREE);

        assertEquals("DECISIONTREE", file.getFileName().toString());
        assertTrue(Files.size(file) > 0);

        Classifier loaded = ModelIO.load(dir, ModelName.DECISIONTREE);
        for (int i = 0; i < 50; i++) {
            assertArrayEquals(model.distributionForInstance(small.instance(i)),
                    loaded.distributionForInstance(small.instance(i)), 1e-12);
        }
    }
}
