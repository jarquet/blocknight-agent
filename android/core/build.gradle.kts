// Pure-Kotlin agent logic: rules engine and placement enumerator, encoder, policy, board parser,
// gesture planning and the state machine. No Android dependencies, so everything here is tested
// on the JVM against the shared vectors and golden screenshots (no device needed).
plugins {
    kotlin("jvm")
}

kotlin { jvmToolchain(17) }

val onnxVersion = "1.32.0"

dependencies {
    // The app supplies onnxruntime-android; JVM tests use the desktop build. Same Java API.
    compileOnly("com.microsoft.onnxruntime:onnxruntime:$onnxVersion")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:$onnxVersion")
    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.13.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
    testImplementation("org.json:json:20250517")
}

tasks.test {
    useJUnitPlatform()
    systemProperty("repoRoot", rootDir.parentFile.absolutePath)
    maxHeapSize = "1g"
}
