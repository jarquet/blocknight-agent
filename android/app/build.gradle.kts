// The phone app: an AccessibilityService that screenshots Block Night, runs the agent in core/, and taps
// the Buttons-mode pad. No INTERNET permission (see AndroidManifest.xml).
plugins {
    id("com.android.application")
}

android {
    namespace = "dev.blocknightagent.agent"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.blocknightagent.agent"
        minSdk = 30        // AccessibilityService.takeScreenshot
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += "arm64-v8a" }  // the S22; keeps ONNX Runtime to one native library
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

// Ship every exported model (export/<name>.onnx and its <name>.json) as assets/models/, instead of keeping a
// second copy. The app lets you pick one (ModelStore).
abstract class CopyModel : DefaultTask() {
    @get:InputFiles abstract val models: ConfigurableFileCollection
    @get:OutputDirectory abstract val outDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outDir.get().asFile.resolve("models")
        out.deleteRecursively()
        out.mkdirs()
        models.files.forEach { it.copyTo(out.resolve(it.name), overwrite = true) }
    }
}

val copyModel = tasks.register<CopyModel>("copyModel") {
    models.from(rootDir.parentFile.resolve("export").listFiles { f -> f.extension == "onnx" || f.extension == "json" || f.extension == "bin" })
}

androidComponents {
    onVariants { variant -> variant.sources.assets?.addGeneratedSourceDirectory(copyModel, CopyModel::outDir) }
}

dependencies {
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}

// Fail the build if any library sneaks INTERNET back into the merged manifest.
afterEvaluate {
    tasks.matching { it.name.startsWith("process") && it.name.endsWith("MainManifest") }.configureEach {
        doLast {
            outputs.files.asFileTree.matching { include("**/AndroidManifest.xml") }.forEach { f ->
                check("android.permission.INTERNET" !in f.readText()) { "INTERNET permission in merged manifest $f" }
            }
        }
    }
}
