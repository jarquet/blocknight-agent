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

// Ship the exported model from the repo's export/ folder instead of keeping a second copy.
abstract class CopyModel : DefaultTask() {
    @get:InputFile abstract val model: RegularFileProperty
    @get:OutputDirectory abstract val outDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outDir.get().asFile
        out.mkdirs()
        model.get().asFile.copyTo(out.resolve(model.get().asFile.name), overwrite = true)
    }
}

val copyModel = tasks.register<CopyModel>("copyModel") {
    model.set(rootDir.parentFile.resolve("export/value_v1.onnx"))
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
