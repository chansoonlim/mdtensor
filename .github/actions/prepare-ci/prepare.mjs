// Run as a node24 action so the official cache client gets the runner's cache
// service environment. No npm install or credentials in the build container.
import { execFile, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { appendFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { promisify } from 'node:util'

const { env } = process
const { RUNNER_TEMP, PHASE, COMPILER, VARIANT, GITHUB_SHA } = env
const root = join(RUNNER_TEMP, 'mdtensor-ci')
const tmp = mkdtempSync(join(RUNNER_TEMP, 'prepare-ci-'))
const caches = ['downloads', 'repos', 'build']
const start = Date.now()
const output = (key, value) => appendFileSync(env.GITHUB_OUTPUT, `${key}=${value}\n`)
const exec = promisify(execFile)
const dockerEnv = { ...env, DOCKER_CONFIG: tmp }
delete dockerEnv.GH_TOKEN
delete dockerEnv.ACTIONS_RUNTIME_TOKEN
const token = env.GH_TOKEN || ''
delete env.GH_TOKEN // passed only to the image planning script below

function run(cmd, args, childEnv) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { env: childEnv, stdio: 'inherit' })
    child.on('error', reject)
    child.on('close', code => code === 0 ? resolve() : reject(new Error(`${cmd} exited ${code}`)))
  })
}

// The runner normally downloads actions/cache/save alongside the restore-only
// entry point. Verify the pinned v6.1.0 bundle even if the runner layout changes.
async function cacheClient() {
  const ref = '55cc8345863c7cc4c66a329aec7e433d2d1c52a9'
  const source = 'dist/restore-only/index.js'
  let bytes
  try {
    bytes = readFileSync(join(RUNNER_TEMP, '..', '_actions/actions/cache', ref, source))
  } catch {
    const res = await fetch(`https://raw.githubusercontent.com/actions/cache/${ref}/${source}`,
      { signal: AbortSignal.timeout(10000) })
    if (!res.ok) throw new Error(`cache client HTTP ${res.status}`)
    bytes = Buffer.from(await res.arrayBuffer())
  }
  if (createHash('sha256').update(bytes).digest('hex') !==
      '8522c6be9a4650a3b1571f7222293f262cc4c4708fbe061d8ed04654d476cf16') {
    throw new Error('Unexpected actions/cache restore bundle')
  }
  writeFileSync(join(tmp, 'restore.mjs'), bytes)
}

function reset(name) {
  const path = join(root, name)
  rmSync(path, { recursive: true, force: true })
  mkdirSync(path, { recursive: true })
}

async function restore(name, key, prefix = '') {
  const t = Date.now()
  const file = join(tmp, name)
  writeFileSync(file, '')
  await run(process.execPath, [join(tmp, 'restore.mjs')], {
    ...env, GITHUB_OUTPUT: file, INPUT_PATH: join(root, name),
    INPUT_KEY: key, 'INPUT_RESTORE-KEYS': prefix,
  })
  // @actions/core writes multiline outputs with a per-output delimiter.
  const matched = readFileSync(file, 'utf8').match(/^cache-matched-key<<[^\n]+\n([^\n]+)/m)?.[1]
  const partial = prefix && matched?.startsWith(prefix)
  if (matched !== key && !partial) reset(name)
  const ms = Date.now() - t
  console.log(`${name}: ${matched === key ? 'exact' : partial ? 'partial' : 'miss'} (${ms} ms)`)
  return { name, key, hit: matched === key, ms }
}

async function restoreAll(recipe, strategy, digest) {
  const begin = Date.now()
  const base = `v3-${env.RUNNER_OS}-${env.RUNNER_ARCH}-${recipe}-${env.DEPS}`
  const tool = `${base}-${strategy}-${COMPILER}-${digest.slice(7)}`
  const build = `bazel-build-${tool}-${VARIANT}-`
  const results = await Promise.allSettled([
    restore('downloads', `bazel-downloads-${base}`),
    restore('repos', `bazel-repos-${tool}`),
    restore('build', build + GITHUB_SHA, build),
  ])
  // Join every extractor before a retry, fallback or test can reuse its path.
  for (const r of results) if (r.status === 'rejected') throw r.reason
  return { begin, end: Date.now(), entries: results.map(r => r.value) }
}

async function inspect(tag) {
  try {
    const { stdout } = await exec('docker', ['buildx', 'imagetools', 'inspect', tag],
      { env: dockerEnv, timeout: 8000 })
    return stdout.match(/^Digest:\s+(sha256:[a-f0-9]{64})\s*$/m)?.[1]
  } catch {
    return undefined
  }
}

async function prepare(plan, strategy, client) {
  const local = strategy === 'local'
  const tag = local ? 'mdtensor-ci:local' : plan[strategy]
  if (local) strategy = 'cache'
  // Pin the pull to the same manifest used for the cache key, even on a
  // concurrent republish. If inspection fails, read the digest after the pull.
  const digest = local ? null : await inspect(tag)
  const repo = tag.split(':')[0]
  const ref = digest ? repo + '@' + digest : tag
  const pull = async () => {
    if (local) await run('bash', ['.github/ci/images.sh', 'local'], dockerEnv)
    else await run('docker', ['pull', ref], dockerEnv)
    const { stdout } = await exec('docker', ['image', 'inspect', ref], { env: dockerEnv })
    const [{ Id: image, RepoDigests: manifests }] = JSON.parse(stdout)
    if (!/^sha256:[a-f0-9]{64}$/.test(image)) throw new Error('Invalid local image ID')
    const manifest = manifests?.find(x => x.startsWith(repo + '@sha256:'))?.split('@')[1]
    console.log(`Using ${tag} (${image})`)
    return { image, ready: Date.now(), identity: local ? image : manifest || image }
  }
  const pending = pull()
  const [image, cache] = await Promise.allSettled([pending, (async () => {
    if (PHASE === 'cold') return null
    const error = await client
    if (error) throw error
    return restoreAll(plan.recipe, strategy, digest || (await pending).identity)
  })()])
  if (image.status === 'rejected') {
    if (PHASE !== 'ci' || local) throw image.reason
    console.warn(`::warning::${tag} unavailable. Discarding its caches and trying fallback.`)
    caches.forEach(reset)
    return null
  }
  if (cache.status === 'rejected') {
    if (PHASE !== 'ci') throw cache.reason
    console.warn(`::warning::Cache restore unavailable (${cache.reason.message}). Testing without caches.`)
    caches.forEach(reset)
  }
  const { ready } = image.value
  output('image', image.value.image)
  output('strategy', strategy)
  output('start', start)
  output('ready', ready)
  output('restore_start', cache.value?.begin ?? ready)
  output('restored', cache.value?.end ?? ready)
  output('repo_ms', cache.value?.entries.find(r => r.name === 'repos').ms ?? 0)
  for (const { name, key, hit } of cache.value?.entries ?? []) {
    output(name, key)
    output(name + '_hit', hit)
  }
  return true
}

try {
  caches.forEach(reset)
  mkdirSync(join(root, 'profiles'), { recursive: true })
  await run('bash', ['.github/ci/images.sh', 'plan'], { ...dockerEnv, GH_TOKEN: token })
  const plan = JSON.parse(readFileSync(join(tmp, 'plan.json')))
  const requested = COMPILER === 'clang' ? env.LLVM_SOURCE : 'cache'
  if (!['cache', 'image', 'slim'].includes(requested)) throw new Error('Unknown LLVM source')
  const client = PHASE === 'cold' ? null : cacheClient().catch(error => error)
  const choices = [requested]
  if (PHASE === 'ci') {
    if (requested === 'slim') choices.push('image')
    choices.push('local')
  }
  for (const strategy of choices) {
    if (await prepare(plan, strategy, client)) break
  }
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
