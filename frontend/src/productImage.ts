/** 产品展示图：按产品 id 映射到本地商务插画，避免依赖会失效的外链。 */
const LOCAL_IMAGE_COUNT = 12;

function toProductId(value: unknown): number | null {
  if (typeof value === 'number' && Number.isInteger(value) && value > 0) return value;
  if (typeof value === 'string') {
    const match = value.trim().match(/^(\d+)$/);
    if (match) {
      const id = Number(match[1]);
      if (id > 0) return id;
    }
  }
  return null;
}

/** 从可能是 Product 或 additional_info 里产品对象的结构中解析出产品 id。 */
function findProductId(product: unknown): number | null {
  if (!product || typeof product !== 'object') return null;
  const record = product as Record<string, unknown>;
  // 常见字段：id / product_id；有些来源 id 是 "product-3" 之类
  for (const key of ['product_id', 'id']) {
    const direct = toProductId(record[key]);
    if (direct !== null) return direct;
    if (typeof record[key] === 'string') {
      const m = (record[key] as string).match(/(\d+)/);
      if (m) {
        const n = Number(m[1]);
        if (n > 0 && n <= LOCAL_IMAGE_COUNT) return n;
      }
    }
  }
  return null;
}

/** 优先返回本地插画地址；无法解析产品 id 时回退到后端给的 image_url。 */
export function productImageUrl(product: unknown, fallbackUrl?: string | null): string | null {
  const id = findProductId(product);
  if (id !== null && id <= LOCAL_IMAGE_COUNT) {
    return `/products/product-${id}.svg`;
  }
  return fallbackUrl ?? null;
}
