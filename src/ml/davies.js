/**
 * Distribution of a linear combination of chi-squared variables by Davies'
 * (1980) characteristic-function inversion, AS 155 ("The distribution of a
 * linear combination of chi^2 random variables", JRSS C 29, 323-333).
 * A line-by-line port of mgcv's davies.c (Wood, 2020), with its psum.chisq
 * defaults, so the smooth-term p-values of a GAM summary match mgcv's.
 */

const SCALE_FACTOR = 1.157920892373162e77; // 2^256

// R's logcf: continued fraction for log1pmx
function logcf(x, i, d, eps) {
  let c1 = 2 * d;
  let c2 = i + d;
  let c4 = c2 + d;
  let a1 = c2;
  let b1 = i * (c2 - i * x);
  let b2 = d * d * x;
  let a2 = c4 * c2 - b2;
  b2 = c4 * b1 - i * b2;
  while (Math.abs(a2 * b1 - a1 * b2) > Math.abs(eps * b1 * b2)) {
    let c3 = c2 * c2 * x;
    c2 += d;
    c4 += d;
    a1 = c4 * a2 - c3 * a1;
    b1 = c4 * b2 - c3 * b1;
    c3 = c1 * c1 * x;
    c1 += d;
    c4 += d;
    a2 = c4 * a1 - c3 * a2;
    b2 = c4 * b1 - c3 * b2;
    if (Math.abs(b2) > SCALE_FACTOR) {
      a1 /= SCALE_FACTOR;
      b1 /= SCALE_FACTOR;
      a2 /= SCALE_FACTOR;
      b2 /= SCALE_FACTOR;
    } else if (Math.abs(b2) < 1 / SCALE_FACTOR) {
      a1 *= SCALE_FACTOR;
      b1 *= SCALE_FACTOR;
      a2 *= SCALE_FACTOR;
      b2 *= SCALE_FACTOR;
    }
  }
  return a2 / b2;
}

/** R's log1pmx(x) = log(1 + x) - x, accurate near 0 */
export function log1pmx(x) {
  const minLog1Value = -0.79149064;
  if (x > 1 || x < minLog1Value) return Math.log1p(x) - x;
  const r = x / (2 + x);
  const y = r * r;
  if (Math.abs(x) < 1e-2) {
    const two = 2;
    return r * ((((two / 9 * y + two / 7) * y + two / 5) * y + two / 3) * y - x);
  }
  return r * (2 * y * logcf(y, 3, 2, 1e-14) - x);
}

function ln1(x, first) {
  return first ? Math.log1p(x) : log1pmx(x);
}

function errbd(u, sigsq, r, n, lb, nc) {
  let cx = u * sigsq;
  let sum1 = u * cx;
  u *= 2;
  for (let j = r - 1; j >= 0; j--) {
    const nj = n[j];
    const lj = lb[j];
    const ncj = nc[j];
    const x = u * lj;
    const y = 1 - x;
    cx += (lj * (ncj / y + nj)) / y;
    const xy = x / y;
    sum1 = sum1 + ncj * xy * xy + nj * (x * xy + ln1(-x, false));
  }
  return { value: Math.exp(-0.5 * sum1), cx };
}

function ctff(accx, upn, mean, lmin, lmax, sigsq, r, n, lb, nc) {
  let u2 = upn;
  let u1 = 0;
  let c1 = mean;
  let c2;
  const rb = u2 > 0 ? 2 * lmax : 2 * lmin;
  for (;;) {
    const e = errbd(u2 / (1 + u2 * rb), sigsq, r, n, lb, nc);
    c2 = e.cx;
    if (e.value <= accx) break;
    u1 = u2;
    c1 = c2;
    u2 *= 2;
  }
  for (;;) {
    if ((c1 - mean) / (c2 - mean) >= 0.9) break;
    const u = (u1 + u2) * 0.5;
    const e = errbd(u / (1 + u * rb), sigsq, r, n, lb, nc);
    if (e.value > accx) {
      u1 = u;
      c1 = e.cx;
    } else {
      u2 = u;
      c2 = e.cx;
    }
  }
  return { c: c2, upn: u2 };
}

function truncation(u, tausq, sigsq, r, n, lb, nc) {
  const pi = Math.PI;
  let sum1 = 0;
  let prod2 = 0;
  let prod3 = 0;
  let s = 0;
  const sum2 = (sigsq + tausq) * u * u;
  let prod1 = 2 * sum2;
  u *= 2;
  for (let j = 0; j < r; j++) {
    const lj = lb[j];
    const ncj = nc[j];
    const nj = n[j];
    let x = u * lj;
    x *= x;
    sum1 += (ncj * x) / (1 + x);
    if (x > 1) {
      prod2 += nj * Math.log(x);
      prod3 += nj * ln1(x, true);
      s += nj;
    } else prod1 += nj * ln1(x, true);
  }
  sum1 *= 0.5;
  prod2 += prod1;
  prod3 += prod1;
  let x = Math.exp(-sum1 - 0.25 * prod2) / pi;
  const y = Math.exp(-sum1 - 0.25 * prod3) / pi;
  let err1 = s === 0 ? 1 : (2 * x) / s;
  let err2 = prod3 > 1 ? 2.5 * y : 1;
  if (err2 < err1) err1 = err2;
  x = 0.5 * sum2;
  err2 = x <= y ? 1 : y / x;
  return err1 < err2 ? err1 : err2;
}

function findu(utx, accx, sigsq, r, n, lb, nc) {
  const a = [2.0, 1.4, 1.2, 1.1];
  let ut = utx;
  let u = ut * 0.25;
  if (truncation(u, 0, sigsq, r, n, lb, nc) > accx) {
    while (truncation(ut, 0, sigsq, r, n, lb, nc) > accx) ut *= 4;
  } else {
    ut = u;
    u /= 4;
    while (truncation(u, 0, sigsq, r, n, lb, nc) <= accx) {
      ut = u;
      u /= 4;
    }
  }
  for (let i = 0; i < 4; i++) {
    u = ut / a[i];
    if (truncation(u, 0, sigsq, r, n, lb, nc) <= accx) ut = u;
  }
  return ut;
}

function integrate(nterm, interv, tausq, main, c, _acc, sigsq, r, n, lb, nc, out) {
  const pi = Math.PI;
  const inpi = interv / pi;
  for (let k = nterm; k >= 0; k--) {
    const u = (k + 0.5) * interv;
    let sum1 = -2 * u * c;
    let sum2 = Math.abs(sum1);
    let sum3 = -0.5 * sigsq * u * u;
    for (let j = r - 1; j >= 0; j--) {
      const nj = n[j];
      const x = 2 * lb[j] * u;
      let y = x * x;
      sum3 -= 0.25 * nj * ln1(y, true);
      y = (nc[j] * x) / (1 + y);
      const z = nj * Math.atan(x) + y;
      sum1 += z;
      sum2 += Math.abs(z);
      sum3 += -0.5 * x * y;
    }
    let x = (inpi * Math.exp(sum3)) / u;
    if (!main) x *= 1 - Math.exp(-0.5 * tausq * u * u);
    out.intl += Math.sin(0.5 * sum1) * x;
    out.ersm += 0.5 * sum2 * x;
  }
}

function cfe(x, th, ln28, r, n, lb, nc) {
  const pi = Math.PI;
  let axl = Math.abs(x);
  const sxl = x < 0 ? -1 : 1;
  let sum1 = 0;
  for (let j = r - 1; j >= 0; j--) {
    const t = th[j];
    if (lb[t] * sxl > 0) {
      const lj = Math.abs(lb[t]);
      const axl1 = axl - lj * (n[t] + nc[t]);
      const axl2 = lj / ln28;
      if (axl1 > axl2) axl = axl1;
      else {
        if (axl > axl2) axl = axl2;
        sum1 = (axl - axl1) / lj;
        for (let k = j - 1; k >= 0; k--) sum1 += n[th[k]] + nc[th[k]];
        break;
      }
    }
  }
  if (sum1 > 100) return { value: 1, fail: true };
  return { value: Math.pow(2, sum1 * 0.25) / (pi * axl * axl), fail: false };
}

/**
 * Pr(Q < c), Q = sum_j lb[j] X_j + sigma X_0, X_j ~ chi^2_{n[j]}(nc[j]),
 * X_0 ~ N(0, 1). As mgcv's davies().
 * @returns {{p: number, ifault: number}}
 */
export function davies(lb, nc, n, sigma, c, lim, acc) {
  const r = lb.length;
  const ln28 = Math.log(2) / 8;
  const pi = Math.PI;
  let ifault = 0;
  const out = { intl: 0, ersm: 0 };
  let acc1 = acc;
  // th = order(|lb|, decreasing = TRUE)
  const th = Array.from({ length: r }, (_, j) => j).sort((a, b) => Math.abs(lb[b]) - Math.abs(lb[a]));
  let sigsq = sigma * sigma;
  let sd = sigsq;
  let lmax = 0;
  let lmin = 0;
  let mean = 0;
  for (let j = 0; j < r; j++) {
    const nj = n[j];
    const lj = lb[j];
    const ncj = nc[j];
    if (nj < 0 || ncj < 0) return { p: NaN, ifault: 3 };
    sd += lj * lj * (2 * nj + 4 * ncj);
    mean += lj * (nj + ncj);
    if (lmax < lj) lmax = lj;
    else if (lmin > lj) lmin = lj;
  }
  if (sd === 0) return { p: c > 0 ? 1 : 0, ifault: 0 };
  if (lmin === 0 && lmax === 0 && sigma === 0) return { p: NaN, ifault: 3 };
  sd = Math.sqrt(sd);
  const almx = lmax < -lmin ? -lmin : lmax;
  let utx = 16 / sd;
  let up = 4.5 / sd;
  let un = -up;
  utx = findu(utx, 0.5 * acc1, sigsq, r, n, lb, nc);
  if (c !== 0 && almx > 0.07 * sd) {
    const cf = cfe(c, th, ln28, r, n, lb, nc);
    const tausq = (0.25 * acc1) / cf.value;
    if (!cf.fail) {
      if (truncation(utx, tausq, sigsq, r, n, lb, nc) < 0.2 * acc1) {
        sigsq += tausq;
        utx = findu(utx, 0.25 * acc1, sigsq, r, n, lb, nc);
      }
    }
  }
  acc1 *= 0.5;
  let intv;
  let nt;
  for (;;) {
    const cu = ctff(acc1, up, mean, lmin, lmax, sigsq, r, n, lb, nc);
    up = cu.upn;
    const d1 = cu.c - c;
    if (d1 < 0) return { p: 1, ifault: 0 };
    const cl = ctff(acc1, un, mean, lmin, lmax, sigsq, r, n, lb, nc);
    un = cl.upn;
    const d2 = c - cl.c;
    if (d2 < 0) return { p: 0, ifault: 0 };
    intv = d1 > d2 ? (2 * pi) / d1 : (2 * pi) / d2;
    let x = utx / intv;
    nt = Math.floor(x);
    if (x - nt > 0.5) nt++;
    x = 3 / Math.sqrt(acc1);
    let ntm = Math.floor(x);
    if (x - ntm > 0.5) ntm++;
    if (nt > ntm * 1.5) {
      const intv1 = utx / ntm;
      x = (2 * pi) / intv1;
      if (x <= Math.abs(c)) break;
      const ca = cfe(c - x, th, ln28, r, n, lb, nc);
      const cb = cfe(c + x, th, ln28, r, n, lb, nc);
      const tausq = (0.33 * acc1) / (1.1 * (ca.value + cb.value));
      if (cb.fail) break;
      acc1 *= 0.67;
      if (ntm > lim) return { p: -1, ifault: 0 };
      integrate(ntm, intv1, tausq, false, c, acc, sigsq, r, n, lb, nc, out);
      lim -= ntm;
      sigsq += tausq;
      utx = findu(utx, 0.25 * acc1, sigsq, r, n, lb, nc);
      acc1 *= 0.75;
    } else break;
  }
  if (nt > lim) return { p: -1, ifault: 1 };
  integrate(nt, intv, 0, true, c, acc, sigsq, r, n, lb, nc, out);
  const p = 0.5 - out.intl;
  const x = out.ersm + acc / 10;
  let j = 1;
  for (let i = 0; i < 4; i++) {
    if (j * x === j * out.ersm) ifault = 2;
    j *= 2;
  }
  return { p, ifault };
}
