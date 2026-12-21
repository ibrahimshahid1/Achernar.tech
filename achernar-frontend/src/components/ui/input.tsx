import * as React from "react"
import { cn } from "@/lib/utils"

function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      autoComplete="off"
      data-slot="input"
      className={cn(
        "h-(--control-h) w-full min-w-0 rounded-md border border-border-strong bg-surface-2 px-2 py-0.5 text-(length:--control-text) transition-[color,background-color,border-color] duration-100 file:inline-flex file:h-6 file:border-0 file:bg-transparent file:text-base file:font-medium file:text-foreground placeholder:text-muted-foreground focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring disabled:pointer-events-none disabled:cursor-not-allowed disabled:border-border disabled:text-fg-disabled aria-invalid:border-destructive",
        className
      )}
      {...props}
    />
  )
}

export { Input }
