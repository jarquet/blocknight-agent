// Ground-truth oracle: compiles Block Night's own rules engine (core/model, random, rules, search)
// from a pinned checkout and writes replay logs that the Python reference sim must reproduce.
// Usage: <blocknight>/gradlew -p tools/oracle run -PblocknightDir=<blocknight> --args="--out ../../testdata/oracle"
plugins {
    kotlin("jvm") version "2.4.20"
    kotlin("plugin.serialization") version "2.4.20"
    application
}

val blocknightDir: String = (findProperty("blocknightDir") as String?)
    ?: error("pass -PblocknightDir=<path to the Block Night checkout at the pinned commit>")

val engineSources by tasks.registering(Sync::class) {
    from("$blocknightDir/core/src/main/kotlin") {
        include("pt/tiago/blocknight/core/model/**", "pt/tiago/blocknight/core/random/**")
        include("pt/tiago/blocknight/core/rules/**", "pt/tiago/blocknight/core/search/**")
    }
    into(layout.buildDirectory.dir("engine-src"))
}

kotlin {
    jvmToolchain(17)
    sourceSets["main"].kotlin.srcDir(engineSources)
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.11.0")
}

application { mainClass.set("pt.tiago.blocknight.core.oracle.MainKt") }

tasks.named<JavaExec>("run") { workingDir = projectDir }
