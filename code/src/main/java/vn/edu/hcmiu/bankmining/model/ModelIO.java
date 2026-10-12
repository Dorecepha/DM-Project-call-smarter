package vn.edu.hcmiu.bankmining.model;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import weka.classifiers.Classifier;
import weka.core.SerializationHelper;

/**
 * Writes and reads binary model files named exactly after the model, e.g. {@code DECISIONTREE}
 * (no extension), as the assignment requires.
 */
public final class ModelIO {

    private ModelIO() {
    }

    /** Path of the model file for {@code name} inside {@code dir}. */
    public static Path modelFile(Path dir, ModelName name) {
        return dir.resolve(name.name());
    }

    /** Serialises a trained classifier to {@code dir/NAME}; returns the file written. */
    public static Path save(Classifier model, Path dir, ModelName name) throws Exception {
        try {
            Files.createDirectories(dir);
        } catch (IOException e) {
            throw new IOException("Cannot create output directory " + dir, e);
        }
        Path file = modelFile(dir, name);
        SerializationHelper.write(file.toString(), model);
        return file;
    }

    /** Reads {@code dir/NAME} back. */
    public static Classifier load(Path dir, ModelName name) throws Exception {
        return load(modelFile(dir, name));
    }

    /** Reads a model file written by {@link #save}. */
    public static Classifier load(Path file) throws Exception {
        if (!Files.isRegularFile(file)) {
            throw new FileNotFoundException("Model file not found: " + file);
        }
        return (Classifier) SerializationHelper.read(file.toString());
    }
}
