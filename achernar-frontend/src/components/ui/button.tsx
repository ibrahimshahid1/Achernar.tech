import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "@/lib/utils"
import { Slot } from "radix-ui"

// Focusable primitives transition color, background and border only:
// transition-colors also covers outline-color, which would fade the focus
// ring in from currentColor instead of showing it at once.
const buttonVariants = cva(
  "group/button inline-flex min-h-(--hit-min) shrink-0 items-center justify-center rounded-md border border-transparent bg-clip-padding text-base font-medium whitespace-nowrap transition-[color,background-color,border-color] duration-100 select-none focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring disabled:pointer-events-none disabled:text-fg-disabled aria-invalid:border-destructive [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
  {
    variants: {
      variant: {
        // Night: primary actions are outline-only (plan 3.4), hover included.
        default:
          "bg-primary text-primary-foreground hover:bg-primary/80 disabled:border-border disabled:bg-transparent night:border night:border-primary night:bg-transparent night:text-primary night:hover:bg-selection",
        outline:
          "border-border-strong bg-surface-2 hover:bg-surface-3 hover:text-foreground aria-expanded:bg-surface-3 aria-expanded:text-foreground disabled:border-border disabled:bg-transparent",
        secondary:
          "bg-secondary text-secondary-foreground hover:bg-surface-3 aria-expanded:bg-surface-3 aria-expanded:text-secondary-foreground disabled:border-border disabled:bg-transparent",
        ghost:
          "hover:bg-muted hover:text-foreground aria-expanded:bg-muted aria-expanded:text-foreground",
        destructive:
          "border-destructive bg-destructive/10 text-destructive hover:bg-destructive/20 disabled:border-border disabled:bg-transparent",
        link: "text-link underline underline-offset-4",
      },
      // Every size is at least 24 px (WCAG 2.5.8); min-h-(--hit-min) and
      // min-w-(--hit-min) raise them to 44 px on coarse pointers (plan 3.9).
      size: {
        default:
          "h-(--control-h) gap-1 px-2 has-data-[icon=inline-end]:pr-1.5 has-data-[icon=inline-start]:pl-1.5",
        xs: "h-6 gap-1 rounded-sm px-2 text-xs has-data-[icon=inline-end]:pr-1.5 has-data-[icon=inline-start]:pl-1.5 [&_svg:not([class*='size-'])]:size-3.5",
        sm: "h-6 gap-1 px-2 has-data-[icon=inline-end]:pr-1.5 has-data-[icon=inline-start]:pl-1.5 [&_svg:not([class*='size-'])]:size-3.5",
        lg: "h-(--control-h) gap-1 px-2.5 has-data-[icon=inline-end]:pr-2 has-data-[icon=inline-start]:pl-2",
        icon: "size-(--control-h) min-w-(--hit-min)",
        "icon-xs": "size-6 min-w-(--hit-min) rounded-sm [&_svg:not([class*='size-'])]:size-3.5",
        "icon-sm": "size-6 min-w-(--hit-min) [&_svg:not([class*='size-'])]:size-3.5",
        "icon-lg": "size-(--control-h) min-w-(--hit-min)",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

function Button({
  className,
  variant = "default",
  size = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean
  }) {
  const Comp = asChild ? Slot.Root : "button"

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      data-size={size}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
}

export { Button, buttonVariants }
