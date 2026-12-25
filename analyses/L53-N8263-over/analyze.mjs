// Reproduces every count in explanations/L53/L53-N8263.yaml. No sampling and no randomness.
// Node 20+: npm install hyparquet@1.17.1 hyparquet-compressors@1.1.1 && node analyze.mjs > results.json
const LAYER = 53, NEURON = 8263, WINDOW = 2048
const POS = 18.1, NEG = -11.14 // pos_q999 and -neg_q999 in fineweb-10m-sparse, rounded
const REPO = 'https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas/resolve/main/pilot/'
const RUNS = [
  { prefix: 'fineweb-10m-sparse', sparse: 'sorted-00000.parquet', bound: false },
  { prefix: 'fineweb-1m', sparse: 'part-00000.parquet', bound: true },
]

// Word rules. They see lower-cased token text and look at most a few tokens ahead.
const AMOUNT = /^(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|half|hundred|hundreds|thousand|thousands|dozen|million|billion)$/
const UNIT = /^(year|month|week|decade|day|century|hour|minute|second|half|third|quarter|hundred|thousand|million|billion|dozen|mile|foot|pound|ton)$/ // makes "a" an amount
const PERIOD = /^(year|years|month|months|week|weeks|weekend|decade|decades|day|days|century|centuries|hours|course|period|summer)$/
const DETERMINER = /^(the|these|this|his|her|their|my|our|its|last|past|next|recent)$/
const RELATIVE = /^(past|last|next|coming|previous|few)$/

export function classify(word, i) {
  const next = k => { let j = k + 1; while (j < k + 3 && word(j) === '') j++; return j } // skips bare spaces
  const amount = k => {
    const j = next(k)
    const w = /^[$£€]$/.test(word(j)) ? word(next(j)) : word(j)
    return /^[$£€]?\d/.test(w) || AMOUNT.test(w) || (/^an?$/.test(w) && UNIT.test(word(j + 1)))
  }
  const span = k => word(k + 1) === 'time' || (DETERMINER.test(word(k + 1)) &&
    (PERIOD.test(word(k + 2)) || PERIOD.test(word(k + 3)) || RELATIVE.test(word(k + 2))))
  const w = word(i)
  if (w === 'just' || w === 'well' || (w === 'little' && word(i - 1) === 'a')) {
    const j = next(i), c = word(j)
    if (/^(over|under|above|below|shy)$/.test(c) && amount(j)) return '+ comparison and amount'
    if (/^(more|less)$/.test(c) && word(j + 1) === 'than' && amount(j + 1)) return '+ comparison and amount'
    return amount(i) ? '+ amount directly' : '+ anything else'
  }
  if (w === 'over') return amount(i) ? '- over, amount' : span(i) ? '- over, time span' : '- over, anything else'
  if (w === 'than') return amount(i) ? '- than, amount' : '- than, anything else'
  return null
}

export async function analyze(hp, compressors, log = () => {}) {
  const open = async path => {
    const file = await hp.asyncBufferFromUrl({ url: REPO + path })
    return { file, metadata: await hp.parquetMetadataAsync(file) }
  }
  const read = (o, columns, rowStart, rowEnd) => hp.parquetReadObjects({ ...o, columns, rowStart, rowEnd, compressors })
  const out = { neuron: `L${LAYER}-N${NEURON}`, thresholds: { positive: POS, negative: NEG }, runs: {} }

  for (const run of RUNS) {
    const summaries = `${run.prefix}/summaries/`
    const tokens = await open(summaries + 'tokens.parquet')
    const text = []
    let at = 0
    for (const g of tokens.metadata.row_groups) {
      const end = at + Number(g.num_rows)
      for (const r of await read(tokens, ['token_str'], at, end)) {
        text.push(r.token_str.replace(/Ġ|ġ/g, ' ').replace(/Ċ|ċ/g, '\\n').trim().toLowerCase())
      }
      at = end
    }
    const word = i => text[i] ?? ''

    const scales = new Float64Array(27648)
    const scaleFile = await open(summaries + 'neuron_scale.parquet')
    for (const r of await read(scaleFile, ['neuron', 'scale'], LAYER * 27648, (LAYER + 1) * 27648)) scales[Number(r.neuron)] = r.scale

    // act for this neuron wherever it was stored; with `bound`, also the weakest stored |act|/scale per token
    const act = new Map()
    const floor = run.bound ? new Float64Array(text.length).fill(Infinity) : null
    const sparse = await open(`${run.prefix}/sparse/layer=${LAYER}/${run.sparse}`)
    at = 0
    for (const g of sparse.metadata.row_groups) {
      const end = at + Number(g.num_rows)
      const s = g.columns.find(c => c.meta_data.path_in_schema[0] === 'neuron').meta_data.statistics
      if (floor || (Number(s.min_value) <= NEURON && Number(s.max_value) >= NEURON)) {
        for (const r of await read(sparse, ['token_idx', 'neuron', 'gate', 'up'], at, end)) {
          const t = Number(r.token_idx), n = Number(r.neuron)
          const a = r.gate / (1 + Math.exp(-r.gate)) * r.up
          if (n === NEURON) act.set(t, a)
          if (floor) floor[t] = Math.min(floor[t], Math.abs(a) / scales[n])
        }
      }
      at = end
      log(run.prefix, at)
    }

    const groups = {}
    for (let i = 0; i < text.length; i++) {
      const pos = i % WINDOW
      if (pos === 0 || pos > WINDOW - 6) continue // the start token, and windows too short to look ahead
      const name = classify(word, i)
      if (!name) continue
      const plus = name[0] === '+'
      const g = groups[name] ??= { cases: 0, pass: 0, stored: 0, ...(floor && { proven_below: 0, undecided: 0 }) }
      g.cases++
      const a = act.get(i)
      if (a !== undefined) g.stored++
      if (a !== undefined && (plus ? a >= POS : a <= NEG)) g.pass++
      else if (floor) {
        // not stored means |act|/scale is at most the weakest stored value for that token
        const ceiling = floor[i] * scales[NEURON]
        if (a !== undefined || ceiling < (plus ? POS : -NEG)) g.proven_below++
        else g.undecided++
      }
    }
    for (const g of Object.values(groups)) g.pass_percent = +(100 * g.pass / g.cases).toFixed(1)
    out.runs[run.prefix] = { tokens: text.length, stored_firings: act.size, groups: Object.fromEntries(Object.entries(groups).sort()) }
  }
  return out
}

if (typeof process !== 'undefined' && process.argv?.[1]?.endsWith('analyze.mjs')) {
  const hp = await import('hyparquet')
  const { compressors } = await import('hyparquet-compressors')
  console.log(JSON.stringify(await analyze(hp, compressors, (...a) => console.error(...a)), null, 2))
}
