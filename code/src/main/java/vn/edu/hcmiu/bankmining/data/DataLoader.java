package vn.edu.hcmiu.bankmining.data;

import java.io.IOException;
import java.io.InputStream;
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

    /**
     * Loads the raw semicolon-separated UCI CSV and sets the class attribute. Every nominal column
     * gets the fixed value list of {@link RawSchema}, so the header never depends on the order of
     * the rows in the file.
     *
     * @throws IOException if a nominal column holds a value outside {@link RawSchema}
     */
    public static Instances loadCsv(Path csv) throws IOException {
        CSVLoader loader = new CSVLoader();
        loader.setFieldSeparator(Config.RAW_CSV_SEPARATOR);
        try {
            loader.setNominalLabelSpecs(RawSchema.labelSpecs());
        } catch (Exception e) {
            throw new IllegalStateException("Bad RawSchema label specs", e);
        }
        Instances data;
        // Read through our own stream and close it: CSVLoader.setSource(File) leaves the file open,
        // which on Windows blocks deleting or overwriting the CSV until the JVM exits.
        try (InputStream in = Files.newInputStream(csv)) {
            loader.setSource(in);
            data = loader.getDataSet();
        } catch (IOException | RuntimeException e) {
            throw new IOException("Cannot read " + csv + ": " + e.getMessage()
                    + " (allowed values of each nominal column: RawSchema / docs/data-contract.md)", e);
        }
        // A stream has no name, so set the relation name the way setSource(File) does: the file
        // name without its extension (it starts the ARFF header, e.g. bank-additional-full-train).
        String name = csv.getFileName().toString();
        int dot = name.lastIndexOf('.');
        data.setRelationName(dot > 0 ? name.substring(0, dot) : name);
        checkNominalColumns(data, csv);
        setClass(data);
        return data;
    }

    /** Every column named in {@link RawSchema} must have been read as nominal with exactly its fixed values. */
    private static void checkNominalColumns(Instances data, Path csv) throws IOException {
        for (java.util.Map.Entry<String, java.util.List<String>> e : RawSchema.NOMINAL_VALUES.entrySet()) {
            Attribute a = data.attribute(e.getKey());
            if (a == null) {
                continue;   // missing columns are reported by the step that needs them
            }
            java.util.List<String> values = new java.util.ArrayList<>();
            for (int v = 0; v < a.numValues(); v++) {
                values.add(a.value(v));
            }
            if (!a.isNominal() || !values.equals(e.getValue())) {
                values.removeAll(e.getValue());
                throw new IOException("Column '" + e.getKey() + "' in " + csv + " has "
                        + (a.isNominal() ? "unknown value(s) " + values : "a non-nominal type")
                        + "; allowed: " + e.getValue() + " (data/RawSchema.java, docs/data-contract.md)");
            }
        }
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
