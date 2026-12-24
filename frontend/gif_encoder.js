/**
 * Lightweight zero-dependency client-side GIF89a encoder (with 256-color RGB332 palette + LZW).
 * Used for one-click animated GIF export directly in the browser without external CDNs or server load.
 */
(function (global) {
  function writeString(buf, str) {
    for (let i = 0; i < str.length; i++) buf.push(str.charCodeAt(i));
  }

  function writeLE16(buf, val) {
    buf.push(val & 0xff, (val >> 8) & 0xff);
  }

  // Fixed RGB332 256-color palette (deterministic, instant quantization!)
  function buildRGB332Palette() {
    const pal = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const r = (i >> 5) & 7;
      const g = (i >> 2) & 7;
      const b = i & 3;
      pal[i * 3] = Math.round((r * 255) / 7);
      pal[i * 3 + 1] = Math.round((g * 255) / 7);
      pal[i * 3 + 2] = Math.round((b * 255) / 3);
    }
    return pal;
  }

  function quantizeRGBA(rgba) {
    const n = rgba.length >> 2;
    const out = new Uint8Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p] >> 5;
      const g = rgba[p + 1] >> 5;
      const b = rgba[p + 2] >> 6;
      out[i] = (r << 5) | (g << 2) | b;
    }
    return out;
  }

  // Standard GIF variable-width LZW compression (minCodeSize = 8)
  function lzwEncode(indices, minCodeSize) {
    const clearCode = 1 << minCodeSize;
    const eoiCode = clearCode + 1;
    let codeSize = minCodeSize + 1;
    let nextCode = eoiCode + 1;
    const maxTable = 4096;

    const bytes = [];
    let bitBuf = 0;
    let bitCount = 0;

    function emit(code) {
      bitBuf |= code << bitCount;
      bitCount += codeSize;
      while (bitCount >= 8) {
        bytes.push(bitBuf & 0xff);
        bitBuf >>= 8;
        bitCount -= 8;
      }
    }

    let dict = new Map();
    function resetDict() {
      dict = new Map();
      codeSize = minCodeSize + 1;
      nextCode = eoiCode + 1;
    }

    emit(clearCode);
    if (indices.length > 0) {
      let prefix = indices[0];
      for (let i = 1; i < indices.length; i++) {
        const k = indices[i];
        const key = (prefix << 8) | k;
        const found = dict.get(key);
        if (found !== undefined) {
          prefix = found;
        } else {
          emit(prefix);
          if (nextCode < maxTable) {
            dict.set(key, nextCode++);
            if (nextCode > 1 << codeSize && codeSize < 12) codeSize++;
          } else {
            emit(clearCode);
            resetDict();
          }
          prefix = k;
        }
      }
      emit(prefix);
    }
    emit(eoiCode);
    if (bitCount > 0) bytes.push(bitBuf & 0xff);
    return bytes;
  }

  function encodeGIF(framesRGBA, width, height, delayCs) {
    const buf = [];
    const palette = buildRGB332Palette();

    // Header
    writeString(buf, 'GIF89a');
    writeLE16(buf, width);
    writeLE16(buf, height);
    buf.push(0xf7, 0x00, 0x00); // Global Color Table flag, 256 colors (2^(7+1))
    for (let i = 0; i < palette.length; i++) buf.push(palette[i]);

    // Netscape 2.0 looping extension (infinite loop)
    buf.push(0x21, 0xff, 0x0b);
    writeString(buf, 'NETSCAPE2.0');
    buf.push(0x03, 0x01, 0x00, 0x00, 0x00);

    for (let f = 0; f < framesRGBA.length; f++) {
      // Graphics Control Extension
      buf.push(0x21, 0xf9, 0x04, 0x04);
      writeLE16(buf, Math.max(2, delayCs));
      buf.push(0x00, 0x00);

      // Image Descriptor
      buf.push(0x2c);
      writeLE16(buf, 0);
      writeLE16(buf, 0);
      writeLE16(buf, width);
      writeLE16(buf, height);
      buf.push(0x00); // no local color table

      // Image Data
      const minCodeSize = 8;
      buf.push(minCodeSize);
      const indexed = quantizeRGBA(framesRGBA[f]);
      const lzw = lzwEncode(indexed, minCodeSize);
      for (let off = 0; off < lzw.length; off += 255) {
        const chunk = lzw.slice(off, off + 255);
        buf.push(chunk.length);
        for (let k = 0; k < chunk.length; k++) buf.push(chunk[k]);
      }
      buf.push(0x00); // block terminator
    }

    // Trailer
    buf.push(0x3b);
    return new Blob([new Uint8Array(buf)], { type: 'image/gif' });
  }

  global.BondBreakGIF = { encodeGIF };
})(window);
