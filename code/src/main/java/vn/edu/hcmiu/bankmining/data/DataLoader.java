package vn.edu.hcmiu.bankmining.data;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import vn.edu.hcmiu.bankmining.Config;
import weka.core.Attribute;
import weka.core.Instances;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVLoader;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Reads the raw CSV and ARFF files and writes ARFF files. No data-mining decisions here.
 */
public final class DataLoader {

    private DataLoader() {
    }

    /** Loads the raw semicolon-separated UCI CSV and sets the class attribute. */
    public static Instances loadCsv(Path csv) throws IOException {
        CSVLoader loader = new CSVLoader();
        loader.setFieldSeparator(Config.RAW_CSV_SEPARATOR);
        loader.setSource(csv.toFile());
        Instances data = loader.getDataSet();
        setClass(data);
        return data;
    }

    /** Loads an ARFF file (e.g. train.arff / test.arff) and sets the class attribute. */
    public static Instances loadArff(Path arff) throws Exception {
        Instances data = DataSource.read(arff.toString());
        setClass(data);
        return data;
    }

    /**
     * Loads an ARFF file to be scored by the {@code predict} command. Unlike {@link #loadArff} the
     * class attribute may be absent (new clients whose answer is not known yet); if a {@code y}
     * column is present it becomes the class.
     */
    public static Instances loadArffForPrediction(Path arff) throws Exception {
        Instances data = DataSource.read(arff.toString());
        if (data.attribute(Config.CLASS_ATTRIBUTE) != null) {
            setClass(data);
        }
        return data;
    }

    /** Writes {@code data} as ARFF, creating the parent directory if needed. */
    public static void saveArff(Instances data, Path out) throws IOException {
        if (out.getParent() != null) {
            Files.createDirectories(out.getParent());
        }
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(out.toFile());
        saver.writeBatch();
    }

    /**
     * Index of {@link Config#POSITIVE_CLASS} ("yes") in the class attribute of {@code data}.
     *
     * @throws IllegalArgumentException if the class is not set or has no such value
     */
    public static int positiveClassIndex(Instances data) {
        if (data.classIndex() < 0) {
            throw new IllegalArgumentException("Dataset '" + data.relationName() + "' has no class set");
        }
        int idx = data.classAttribute().indexOfValue(Config.POSITIVE_CLASS);
        if (idx < 0) {
            throw new IllegalArgumentException("Class attribute '" + data.classAttribute().name()
                    + "' has no value '" + Config.POSITIVE_CLASS + "'");
        }
        return idx;
    }

    /** Sets the class index to the attribute named {@link Config#CLASS_ATTRIBUTE}. */
    public static void setClass(Instances data) {
        data.setClass(requireAttribute(data, Config.CLASS_ATTRIBUTE));
    }

    /** Looks up an attribute by name and fails with a clear message if it is missing. */
    public static Attribute requireAttribute(Instances data, String name) {
        Attribute a = data.attribute(name);
        if (a == null) {
            throw new IllegalArgumentException("Dataset '" + data.relationName()
                    + "' has no attribute named '" + name + "'");
        }
        return a;
    }
}
