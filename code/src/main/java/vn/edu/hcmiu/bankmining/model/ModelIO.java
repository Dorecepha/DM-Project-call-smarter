package vn.edu.hcmiu.bankmining.model;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import weka.classifiers.Classifier;
import weka.core.Instances;
import weka.core.SerializationHelper;

/**
 * Writes and reads binary model files named exactly after the model, e.g. {@code DECISIONTREE}
 * (no extension), as the assignment requires.
 *
 * <p>A file holds the trained classifier followed by the header (attributes, no rows) of the data
 * it was trained on: the same layout the Weka Explorer uses, so the Explorer can load the file
 * too. The {@code predict} command needs the header to map a test file whose columns or nominal
 * values come in a different order (see {@code eval/Predictor}).
 */
public final class ModelIO {

    private ModelIO() {
    }

    /** Path of the model file for {@code name} inside {@code dir}. */
    public static Path modelFile(Path dir, ModelName name) {
        return dir.resolve(name.name());
    }

    /** A trained classifier and the header of its training data, as read back from a model file. */
    public static final class Loaded {
        public final Classifier model;
        /** Header (no rows) of the training data, or {@code null} for a file without one. */
        public final Instances header;

        Loaded(Classifier model, Instances header) {
            this.model = model;
            this.header = header;
        }
    }

    /**
     * Serialises a trained classifier and the header of its training data to {@code dir/NAME};
     * returns the file written.
     */
    public static Path save(Classifier model, Instances trainHeader, Path dir, ModelName name) throws Exception {
        try {
            Files.createDirectories(dir);
        } catch (IOException e) {
            throw new IOException("Cannot create output directory " + dir, e);
        }
        Path file = modelFile(dir, name);
        SerializationHelper.writeAll(file.toString(), new Object[] {model, new Instances(trainHeader, 0)});
        return file;
    }

    /** Reads {@code dir/NAME} back. */
    public static Loaded load(Path dir, ModelName name) throws Exception {
        return load(modelFile(dir, name));
    }

    /**
     * Reads a model file written by {@link #save}. Also reads an older file that holds only the
     * classifier; its {@link Loaded#header} is then {@code null}.
     */
    public static Loaded load(Path file) throws Exception {
        if (!Files.isRegularFile(file)) {
            throw new FileNotFoundException("Model file not found: " + file);
        }
        Object[] parts = SerializationHelper.readAll(file.toString());
        if (parts.length == 0 || !(parts[0] instanceof Classifier)) {
            throw new IOException("Not a Weka model file: " + file);
        }
        Instances header = parts.length > 1 && parts[1] instanceof Instances ? (Instances) parts[1] : null;
        return new Loaded((Classifier) parts[0], header);
    }
}
