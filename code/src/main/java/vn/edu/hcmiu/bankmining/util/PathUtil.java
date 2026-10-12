package vn.edu.hcmiu.bankmining.util;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * All file paths from the command line go through here, so absolute and relative paths
 * behave the same no matter which directory the program is started from.
 */
public final class PathUtil {

    private PathUtil() {
    }

    /** Resolves a user-supplied path (absolute or relative to the working directory). */
    public static Path resolve(String arg) {
        if (arg == null || arg.trim().isEmpty()) {
            throw new IllegalArgumentException("Path argument is empty");
        }
        return Paths.get(arg.trim()).toAbsolutePath().normalize();
    }

    /** Resolves a path and checks that it is an existing regular file. */
    public static Path requireFile(String arg) throws FileNotFoundException {
        Path p = resolve(arg);
        if (!Files.isRegularFile(p)) {
            throw new FileNotFoundException("File not found: " + p
                    + " (given as '" + arg + "', working directory "
                    + Paths.get("").toAbsolutePath() + ")");
        }
        return p;
    }

    /** Resolves a directory path and creates it (and any parents) if needed. */
    public static Path ensureDir(String arg) throws IOException {
        Path p = resolve(arg);
        Files.createDirectories(p);
        return p;
    }
}
