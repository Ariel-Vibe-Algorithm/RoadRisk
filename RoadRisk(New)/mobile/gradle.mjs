// Run the Android project's Gradle wrapper through Java:  node gradle.mjs assembleDebug
// (gradlew.bat fails on Windows because the repository path contains parentheses: "RoadRisk(New)".)
// Needs JAVA_HOME (JDK 21) and the Android SDK (ANDROID_HOME, or android/local.properties).
import { spawnSync } from "node:child_process";
import { join } from "node:path";

const java = process.env.JAVA_HOME ? join(process.env.JAVA_HOME, "bin", "java") : "java";
const args = ["-Xmx64m", "-classpath", join("gradle", "wrapper", "gradle-wrapper.jar"), "org.gradle.wrapper.GradleWrapperMain", ...process.argv.slice(2)];
const r = spawnSync(java, args, { cwd: "android", stdio: "inherit" });
if (r.error) console.error(`Could not run ${java}: ${r.error.message}. Set JAVA_HOME to a JDK 21.`);
process.exit(r.status ?? 1);
