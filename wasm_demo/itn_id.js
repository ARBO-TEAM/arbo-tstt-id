(function (root) {
  'use strict';

  const TOKEN_RE = /[\p{L}\p{N}_]+|\s+|[^\p{L}\p{N}_\s]+/gu;
  const ALNUM_RE = /^[\p{L}\p{N}]+$/u;

  const NONZERO_DIGITS = Object.freeze({
    satu: 1,
    dua: 2,
    tiga: 3,
    empat: 4,
    lima: 5,
    enam: 6,
    tujuh: 7,
    delapan: 8,
    sembilan: 9,
  });

  const DIGITS = Object.freeze({ nol: 0, ...NONZERO_DIGITS });

  const UNITS = [
    [['mili', 'liter'], 'ml'],
    [['mililiter'], 'ml'],
    [['ml'], 'ml'],
    [['kilogram'], 'kg'],
    [['kg'], 'kg'],
    [['sentimeter'], 'cm'],
    [['centimeter'], 'cm'],
    [['cm'], 'cm'],
    [['gram'], 'gr'],
    [['gr'], 'gr'],
    [['liter'], 'L'],
  ];

  const BEFORE_COUNTER_WORDS = new Set([
    'pcs',
    'pis',
    'pack',
    'pak',
    'box',
    'cup',
    'botol',
    'gulung',
    'porsi',
    'lembar',
    'buah',
    'jam',
    'hari',
    'bulan',
    'tahun',
    'beli',
    'gratis',
  ]);

  const AFTER_COUNTER_WORDS = new Set([
    'jam',
    'beli',
    'gratis',
    'tanggal',
    'nomor',
    'no',
    'minimal',
    'maksimal',
    'isi',
  ]);

  const ENGLISH_SHARED_UNITS = new Set([
    'ml',
    'kg',
    'cm',
    'gr',
    'gram',
    'liter',
    'kilogram',
    'centimeter',
  ]);

  const ENGLISH_SHARED_COUNTERS = new Set([
    'pcs',
    'pack',
    'box',
    'cup',
    'no',
    'minimal',
  ]);

  const ID_CONTEXT_WORDS = new Set([
    'nol',
    'satu',
    'dua',
    'tiga',
    'empat',
    'enam',
    'tujuh',
    'delapan',
    'sembilan',
    'sepuluh',
    'sebelas',
    'belas',
    'puluh',
    'seratus',
    'ratus',
    'seribu',
    'ribu',
    'sejuta',
    'juta',
    'rupiah',
    'persen',
    'koma',
    'mililiter',
    'sentimeter',
    'pis',
    'pak',
    'botol',
    'gulung',
    'porsi',
    'lembar',
    'buah',
    'hari',
    'bulan',
    'tahun',
    'beli',
    'tanggal',
    'nomor',
    'maksimal',
    'isi',
    'bungkus',
    'yang',
    'dan',
    'di',
    'ke',
    'dari',
    'ini',
    'itu',
    'untuk',
    'dengan',
    'tidak',
    'bisa',
    'ada',
    'saya',
    'aku',
    'kamu',
    'kami',
    'kita',
    'mereka',
    'dia',
    'sudah',
    'udah',
    'belum',
    'mau',
    'akan',
    'juga',
    'atau',
    'tapi',
    'tetapi',
    'karena',
    'kalau',
    'kalo',
    'jika',
    'jadi',
    'lagi',
    'saja',
    'aja',
    'dong',
    'deh',
    'nih',
    'sih',
    'banget',
    'iya',
    'gak',
    'ga',
    'nggak',
    'enggak',
    'siang',
    'pagi',
    'sore',
    'malam',
    'besok',
    'kemarin',
    'sekarang',
    'nanti',
    'harga',
    'jual',
    'bayar',
    'kirim',
    'pesan',
    'tolong',
    'terima',
    'kasih',
    'mohon',
    'silakan',
    'berapa',
    'apa',
    'siapa',
    'kapan',
    'dimana',
    'kenapa',
    'bagaimana',
    'gimana',
    'sama',
    'buat',
    'pakai',
    'pake',
    'boleh',
    'harus',
    'perlu',
    'ingin',
    'tambah',
    'kurang',
    'lebih',
    'semua',
    'setiap',
    'lain',
    'baru',
    'lama',
    'besar',
    'kecil',
    'banyak',
    'sedikit',
    'murah',
    'mahal',
    'diskon',
    'ongkir',
    'kurir',
    'alamat',
    'pesanan',
    'barang',
    'produk',
    'toko',
    'warung',
    'rumah',
    'kantor',
    'jalan',
    'menit',
    'detik',
    'minggu',
    'orang',
    'berat',
    'beratnya',
    'panjang',
    'panjangnya',
    'ukuran',
    'ukurannya',
    'minum',
    'makan',
    'hubungi',
    'konser',
    'tiket',
    'kopi',
    'gula',
    'air',
    'gudang',
    'garam',
    'bendera',
    'buku',
    'dicoba',
    'dulu',
    'sebentar',
    'cukup',
    'hanya',
    'cuma',
    'masih',
    'sedang',
    'pernah',
  ]);

  const ACRONYMS = Object.freeze({
    cod: 'COD',
    wa: 'WA',
    po: 'PO',
    dp: 'DP',
    vip: 'VIP',
  });

  const NONWORD_PHRASE_CORRECTIONS = [
    [['tuh', 'juribu'], 'tujuh ribu'],
    [['tuh', 'ciribu'], 'tujuh ribu'],
    [['di', 'cuba'], 'dicoba'],
    [['kudang', 'garam'], 'gudang garam'],
  ];

  const NONWORD_WORD_CORRECTIONS = Object.freeze({
    pendera: 'bendera',
    puku: 'buku',
    punggos: 'bungkus',
    punggus: 'bungkus',
    bungus: 'bungkus',
    kudang: 'gudang',
    kudanggaran: 'gudang garam',
    dicuba: 'dicoba',
    nampelas: 'enam belas',
  });

  const NONWORD_LOOKUP = Object.freeze(
    Object.assign(
      {},
      ...NONWORD_PHRASE_CORRECTIONS.map(([phrase, repl]) => ({ [phrase.join(' ')]: repl })),
      NONWORD_WORD_CORRECTIONS,
    ),
  );

  function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  const NONWORD_RE = new RegExp(
    '(?<![\\p{L}\\p{N}_])(?:' +
      [
        ...NONWORD_PHRASE_CORRECTIONS.map(([phrase]) => phrase.map(escapeRegex).join('[ \\t]+')),
        ...Object.keys(NONWORD_WORD_CORRECTIONS).map(escapeRegex),
      ].join('|') +
      ')(?![\\p{L}\\p{N}_])',
    'giu',
  );

  function isUpperChar(ch) {
    return ch === ch.toUpperCase() && ch !== ch.toLowerCase();
  }

  function preserveCase(src, replacement) {
    if (src === src.toUpperCase() && src !== src.toLowerCase()) {
      return replacement.toUpperCase();
    }
    const srcWords = src.trim().split(/[ \t]+/);
    const repWords = replacement.split(' ');
    if (srcWords.length === repWords.length) {
      return repWords
        .map((rw, idx) => (isUpperChar(srcWords[idx][0]) ? rw[0].toUpperCase() + rw.slice(1) : rw))
        .join(' ');
    }
    if (isUpperChar(src[0])) {
      return replacement[0].toUpperCase() + replacement.slice(1);
    }
    return replacement;
  }

  function correctNonwords(text) {
    return text.replace(NONWORD_RE, (raw) => {
      const key = raw.toLowerCase().trim().replace(/[ \t]+/g, ' ');
      return preserveCase(raw, NONWORD_LOOKUP[key]);
    });
  }

  function hasOwn(obj, key) {
    return Object.prototype.hasOwnProperty.call(obj, key);
  }

  function isAsciiDigits(word) {
    return /^[0-9]+$/.test(word);
  }

  function parseSubThousand(words, idx) {
    if (idx >= words.length) {
      return null;
    }
    if (isAsciiDigits(words[idx])) {
      return [BigInt(words[idx]), idx + 1];
    }
    if (words[idx] === 'nol') {
      return [0, idx + 1];
    }

    let total = 0;
    let pos = idx;

    if (words[pos] === 'seratus') {
      total += 100;
      pos += 1;
    } else if (
      hasOwn(NONZERO_DIGITS, words[pos]) &&
      pos + 1 < words.length &&
      words[pos + 1] === 'ratus'
    ) {
      total += NONZERO_DIGITS[words[pos]] * 100;
      pos += 2;
    }

    if (pos < words.length) {
      const cur = words[pos];
      if (cur === 'sepuluh') {
        total += 10;
        pos += 1;
      } else if (cur === 'sebelas') {
        total += 11;
        pos += 1;
      } else if (hasOwn(NONZERO_DIGITS, cur)) {
        const digit = NONZERO_DIGITS[cur];
        if (pos + 1 < words.length && words[pos + 1] === 'belas') {
          total += 10 + digit;
          pos += 2;
        } else if (pos + 1 < words.length && words[pos + 1] === 'puluh') {
          total += digit * 10;
          pos += 2;
          if (
            pos < words.length &&
            hasOwn(NONZERO_DIGITS, words[pos]) &&
            (pos + 1 >= words.length ||
              (words[pos + 1] !== 'belas' &&
                words[pos + 1] !== 'puluh' &&
                words[pos + 1] !== 'ratus'))
          ) {
            total += NONZERO_DIGITS[words[pos]];
            pos += 1;
          }
        } else {
          total += digit;
          pos += 1;
        }
      }
    }

    if (pos === idx) {
      return null;
    }
    return [total, pos];
  }

  function parseFractional(words, idx) {
    if (idx >= words.length) {
      return null;
    }

    let pos = idx;
    const parts = [];
    while (pos < words.length && words[pos] === 'nol') {
      parts.push('0');
      pos += 1;
    }

    if (pos < words.length) {
      const cur = words[pos];
      const nxt = pos + 1 < words.length ? words[pos + 1] : '';
      if (isAsciiDigits(cur)) {
        parts.push(cur);
        pos += 1;
      } else if (
        cur === 'sepuluh' ||
        cur === 'sebelas' ||
        cur === 'seratus' ||
        nxt === 'belas' ||
        nxt === 'puluh' ||
        nxt === 'ratus'
      ) {
        const sub = parseSubThousand(words, pos);
        if (sub !== null) {
          parts.push(String(sub[0]));
          pos = sub[1];
        }
      } else {
        while (pos < words.length && hasOwn(DIGITS, words[pos])) {
          parts.push(String(DIGITS[words[pos]]));
          pos += 1;
        }
      }
    }

    if (parts.length === 0) {
      return null;
    }
    return [parts.join(''), pos];
  }

  function scaleDecimalByPower10(intVal, fracStr, shift) {
    const base = BigInt(intVal) * 10n ** BigInt(shift);
    if (!fracStr) {
      return { intPart: base, extraFrac: '' };
    }
    if (fracStr.length <= shift) {
      const padded = fracStr.padEnd(shift, '0');
      return { intPart: base + BigInt(padded), extraFrac: '' };
    }
    const head = fracStr.slice(0, shift);
    const tail = fracStr.slice(shift).replace(/0+$/, '');
    return { intPart: base + BigInt(head), extraFrac: tail };
  }

  function parseScaledGroup(words, idx, scaleWord) {
    const sub = parseSubThousand(words, idx);
    if (sub === null) {
      return null;
    }
    const [intVal, pos] = sub;
    if (pos < words.length && words[pos] === 'koma') {
      const frac = parseFractional(words, pos + 1);
      if (frac !== null && frac[1] < words.length && words[frac[1]] === scaleWord) {
        return { intVal, fracStr: frac[0], isDecimal: true, endPos: frac[1] + 1 };
      }
    }
    if (intVal > 0 && pos < words.length && words[pos] === scaleWord) {
      return { intVal, fracStr: '', isDecimal: false, endPos: pos + 1 };
    }
    return null;
  }

  function parseNumber(words, idx) {
    let total = 0n;
    let pos = idx;
    let matched = false;

    if (pos < words.length && words[pos] === 'sejuta') {
      total += 1000000n;
      pos += 1;
      matched = true;
    } else {
      const scaled = parseScaledGroup(words, pos, 'juta');
      if (scaled !== null) {
        const res = scaleDecimalByPower10(scaled.intVal, scaled.fracStr, 6);
        total += res.intPart;
        pos = scaled.endPos;
        if (scaled.isDecimal) {
          return {
            intPart: total,
            fracDigits: null,
            normFrac: res.extraFrac,
            endIdx: pos,
          };
        }
        matched = true;
      }
    }

    if (pos < words.length && words[pos] === 'seribu') {
      total += 1000n;
      pos += 1;
      matched = true;
    } else {
      const scaled = parseScaledGroup(words, pos, 'ribu');
      if (scaled !== null) {
        if (!(scaled.isDecimal && matched)) {
          const res = scaleDecimalByPower10(scaled.intVal, scaled.fracStr, 3);
          total += res.intPart;
          pos = scaled.endPos;
          if (scaled.isDecimal) {
            return {
              intPart: total,
              fracDigits: null,
              normFrac: res.extraFrac,
              endIdx: pos,
            };
          }
          matched = true;
        }
      }
    }

    const sub = parseSubThousand(words, pos);
    if (sub !== null && !(matched && (sub[0] === 0 || sub[0] === 0n || sub[0] >= 1000))) {
      total += BigInt(sub[0]);
      pos = sub[1];
      matched = true;
    }

    if (!matched) {
      return null;
    }

    if (pos < words.length && words[pos] === 'koma') {
      const frac = parseFractional(words, pos + 1);
      if (frac !== null) {
        return {
          intPart: total,
          fracDigits: frac[0],
          normFrac: '',
          endIdx: frac[1],
        };
      }
    }

    return {
      intPart: total,
      fracDigits: null,
      normFrac: '',
      endIdx: pos,
    };
  }

  function groupThousandsDot(bigIntVal) {
    return bigIntVal.toString().replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  }

  function formatNumber(num) {
    if (num.fracDigits !== null) {
      return `${num.intPart.toString()},${num.fracDigits}`;
    }
    if (!num.normFrac) {
      return num.intPart.toString();
    }
    return `${num.intPart.toString()},${num.normFrac}`;
  }

  function formatRupiah(num) {
    const grouped = groupThousandsDot(num.intPart);
    if (num.fracDigits !== null) {
      return `Rp ${grouped},${num.fracDigits}`;
    }
    if (!num.normFrac) {
      return `Rp ${grouped}`;
    }
    return `Rp ${grouped},${num.normFrac}`;
  }

  function matchUnit(words, idx) {
    for (let u = 0; u < UNITS.length; u += 1) {
      const [unitWords, suffix] = UNITS[u];
      const end = idx + unitWords.length;
      if (end <= words.length) {
        let eq = true;
        for (let k = 0; k < unitWords.length; k += 1) {
          if (words[idx + k] !== unitWords[k]) {
            eq = false;
            break;
          }
        }
        if (eq) {
          return [suffix, end];
        }
      }
    }
    return null;
  }

  function isHorizontalSpace(token) {
    return token.length > 0 && /^\s+$/.test(token) && !token.includes('\n') && !token.includes('\r');
  }

  function parseSpokenDigitsBeforePersen(words, idx) {
    let pos = idx;
    const digits = [];
    while (pos < words.length && hasOwn(DIGITS, words[pos])) {
      digits.push(String(DIGITS[words[pos]]));
      pos += 1;
    }
    if (digits.length >= 2 && digits.length <= 3 && pos < words.length && words[pos] === 'persen') {
      return [BigInt(digits.join('')), pos + 1];
    }
    return null;
  }

  function hasIndonesianContext(tokens) {
    for (let i = 0; i < tokens.length; i += 1) {
      if (ALNUM_RE.test(tokens[i]) && ID_CONTEXT_WORDS.has(tokens[i].toLowerCase())) {
        return true;
      }
    }
    return false;
  }

  function normalizeWordRun(tokens, wordIndices, idContext) {
    const words = wordIndices.map((i) => tokens[i].toLowerCase());
    const out = [];
    let w = 0;
    const n = words.length;
    let prevUnconvertedDigit = false;

    while (w < n) {
      const parsed = parseNumber(words, w);
      if (parsed !== null) {
        const endW = parsed.endIdx;
        const nextWord = endW < n ? words[endW] : '';
        const prevWord = w > 0 ? words[w - 1] : '';
        const isStandaloneAsciiDigits = endW === w + 1 && isAsciiDigits(words[w]);

        if (nextWord === 'rupiah') {
          out.push(formatRupiah(parsed));
          w = endW + 1;
          prevUnconvertedDigit = false;
          if (w < n) {
            out.push(tokens[wordIndices[w - 1] + 1]);
          }
          continue;
        }

        if (nextWord === 'persen') {
          out.push(`${formatNumber(parsed)}%`);
          w = endW + 1;
          prevUnconvertedDigit = false;
          if (w < n) {
            out.push(tokens[wordIndices[w - 1] + 1]);
          }
          continue;
        }

        if (!prevUnconvertedDigit) {
          const spokenPersen = parseSpokenDigitsBeforePersen(words, w);
          if (spokenPersen !== null) {
            const [val, nextW] = spokenPersen;
            out.push(`${val.toString()}%`);
            w = nextW;
            prevUnconvertedDigit = false;
            if (w < n) {
              out.push(tokens[wordIndices[w - 1] + 1]);
            }
            continue;
          }
        }

        const unitMatch = matchUnit(words, endW);
        if (unitMatch !== null) {
          const [suffix, unitEnd] = unitMatch;
          const isEnglishSharedUnit =
            unitEnd === endW + 1 && ENGLISH_SHARED_UNITS.has(words[endW]);
          if (!(isStandaloneAsciiDigits && isEnglishSharedUnit && !idContext)) {
            out.push(`${formatNumber(parsed)}${suffix}`);
            w = unitEnd;
            prevUnconvertedDigit = false;
            if (w < n) {
              out.push(tokens[wordIndices[w - 1] + 1]);
            }
            continue;
          }
        }

        const isAmbiguousLima = words[w] === 'lima' && endW === w + 1;
        const beforeMatch =
          BEFORE_COUNTER_WORDS.has(nextWord) &&
          !(isAmbiguousLima && !idContext && ENGLISH_SHARED_COUNTERS.has(nextWord));
        const afterMatch =
          AFTER_COUNTER_WORDS.has(prevWord) &&
          !(isAmbiguousLima && !idContext && ENGLISH_SHARED_COUNTERS.has(prevWord));
        if (!isStandaloneAsciiDigits && (beforeMatch || afterMatch)) {
          out.push(formatNumber(parsed));
          w = endW;
          prevUnconvertedDigit = false;
          if (w < n) {
            out.push(tokens[wordIndices[w - 1] + 1]);
          }
          continue;
        }
      }

      const rawWord = tokens[wordIndices[w]];
      out.push(idContext && hasOwn(ACRONYMS, words[w]) ? ACRONYMS[words[w]] : rawWord);
      prevUnconvertedDigit = hasOwn(DIGITS, words[w]);
      w += 1;
      if (w < n) {
        out.push(tokens[wordIndices[w - 1] + 1]);
      }
    }

    return out;
  }

  function normalizeIdItn(text) {
    if (!text) {
      return text;
    }

    const corrected = correctNonwords(text);
    const tokens = corrected.match(TOKEN_RE);
    if (!tokens) {
      return corrected;
    }

    const idContext = hasIndonesianContext(tokens);
    const result = [];
    let i = 0;
    const totalTokens = tokens.length;

    while (i < totalTokens) {
      if (ALNUM_RE.test(tokens[i])) {
        const wordIndices = [i];
        let j = i;
        while (
          j + 2 < totalTokens &&
          isHorizontalSpace(tokens[j + 1]) &&
          ALNUM_RE.test(tokens[j + 2])
        ) {
          j += 2;
          wordIndices.push(j);
        }
        const normalized = normalizeWordRun(tokens, wordIndices, idContext);
        for (let k = 0; k < normalized.length; k += 1) {
          result.push(normalized[k]);
        }
        i = j + 1;
      } else {
        result.push(tokens[i]);
        i += 1;
      }
    }

    return result.join('');
  }

  if (typeof module === 'object' && module && typeof module.exports === 'object') {
    module.exports = { normalizeIdItn };
  }
  if (root) {
    root.normalizeIdItn = normalizeIdItn;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
