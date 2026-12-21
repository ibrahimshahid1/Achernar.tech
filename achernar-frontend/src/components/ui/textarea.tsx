import * as React from "react"
import { cn } from "@/lib/utils"

function Textarea({ className, ...props }: React.ComponentProps<"textarea">) {
  return (
    <textarea
      autoComplete="off"
      data-slot="textarea"
      className={cn(
        "flex field-sizing-content min-h-16 w-full resize-none rounded-md border border-border-strong bg-surface-2 px-2 py-2 text-(length:--control-text) transition-[color,background-color,border-color] duration-100 placeholder:text-muted-foreground focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring disabled:cursor-not-allowed disabled:border-border disabled:text-fg-disabled aria-invalid:border-destructive",
        className
      )}
      {...props}
    />
  )
}

export { Textarea }
