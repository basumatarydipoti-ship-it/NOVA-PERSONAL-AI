plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val novaKeystorePath = System.getenv("NOVA_KEYSTORE_PATH")

android {
    namespace = "com.nova.screencontrol"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.nova.nativepreview"
        minSdk = 26
        targetSdk = 35
        versionCode = 11
        versionName = "1.0.1-native"
    }

    if (!novaKeystorePath.isNullOrBlank()) {
        signingConfigs {
            create("novaStable") {
                storeFile = file(novaKeystorePath)
                storePassword = System.getenv("NOVA_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("NOVA_KEY_ALIAS")
                keyPassword = System.getenv("NOVA_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        getByName("debug") {
            if (!novaKeystorePath.isNullOrBlank()) {
                signingConfig = signingConfigs.getByName("novaStable")
            }
        }
        getByName("release") {
            isMinifyEnabled = false
            if (!novaKeystorePath.isNullOrBlank()) {
                signingConfig = signingConfigs.getByName("novaStable")
            }
        }
    }

    buildFeatures {
        buildConfig = true
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-ktx:1.10.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")

    // Native NOVA interface foundation (Jetpack Compose).
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    debugImplementation("androidx.compose.ui:ui-tooling")
}
