// trellis-server decodes uploads with stb_image, which cannot read WebP, AVIF etc.,
// while the file pickers accept whatever the browser can display. Re-encode those as
// PNG before upload. PNG and JPEG pass through byte-for-byte: a canvas round trip
// premultiplies alpha and would perturb the RGB of pre-matted views.

async function isPngOrJpeg(blob: Blob): Promise<boolean> {
  const b = new Uint8Array(await blob.slice(0, 4).arrayBuffer());
  const png = b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;
  const jpeg = b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
  return png || jpeg;
}

export async function toServerImage(blob: Blob): Promise<Blob> {
  if (await isPngOrJpeg(blob)) return blob;
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    throw new Error("could not decode the input image; convert it to PNG or JPEG");
  }
  try {
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("could not convert the input image to PNG");
    ctx.drawImage(bitmap, 0, 0);
    return await new Promise<Blob>((resolve, reject) =>
      canvas.toBlob(
        (png) => (png ? resolve(png) : reject(new Error("could not convert the input image to PNG"))),
        "image/png",
      ),
    );
  } finally {
    bitmap.close();
  }
}
