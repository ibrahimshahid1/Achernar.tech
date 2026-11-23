import { clsx, type ClassValue } from "clsx";
import { extendTailwindMerge } from "tailwind-merge";

/*
 * tailwind-merge must know the project's type scale (src/styles/theme.css).
 * Without it, an unknown size such as text-micro or text-readout is read as a
 * colour, so cn("text-micro", "text-fg") would silently drop the size.
 * Keep this list in step with the --text-* entries in theme.css.
 */
const twMerge = extendTailwindMerge({
  extend: {
    theme: {
      text: ["micro", "xs", "sm", "base", "md", "lg", "xl", "readout", "readout-lg"],
    },
  },
});

/** Merge class names, letting later Tailwind utilities override earlier ones. */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
