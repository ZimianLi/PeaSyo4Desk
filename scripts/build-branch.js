const { execSync, spawnSync } = require("node:child_process");
const path = require("node:path");

const root = path.resolve(__dirname, "..");

function detectBranch() {
  try {
    const raw = execSync("git rev-parse --abbrev-ref HEAD", {
      cwd: root,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
    if (!raw || raw === "HEAD" || raw === "main" || raw === "master") {
      return "";
    }
    return raw.replace(/[^a-zA-Z0-9._-]/g, "-");
  } catch {
    return "";
  }
}

function runBin(binName, args) {
  const isWin = process.platform === "win32";
  const binPath = path.join(
    root,
    "node_modules",
    ".bin",
    isWin ? `${binName}.cmd` : binName
  );
  const res = spawnSync(binPath, args, {
    cwd: root,
    stdio: "inherit",
    shell: isWin,
    env: {
      ...process.env,
      ELECTRON_BUILDER_ALLOW_UNRESOLVED_DEPENDENCIES: "true",
    },
  });
  if (res.status !== 0) {
    process.exit(res.status || 1);
  }
}

const branch = detectBranch();
const extraArgs = process.argv.slice(2);

console.log(
  branch
    ? `[build-branch] Building for branch suffix: -${branch}`
    : `[build-branch] Building with default artifact names`
);

runBin("nextron", ["build", "--no-pack"]);

const builderArgs = [...extraArgs];
if (branch) {
  // Pass literal ${...} tokens so electron-builder expands them itself.
  builderArgs.push(
    `-c.win.artifactName=\${productName}-\${version}-\${os}-${branch}.\${ext}`,
    `-c.nsis.artifactName=\${productName}-Setup-\${version}-${branch}.\${ext}`
  );
}

runBin("electron-builder", builderArgs);
