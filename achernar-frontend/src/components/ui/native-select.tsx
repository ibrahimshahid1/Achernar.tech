import * as React from "react"
import { cn } from "@/lib/utils"
import { ChevronDownIcon } from "lucide-react"

type NativeSelectProps = Omit<React.ComponentProps<"select">, "size"> & {
  size?: "sm" | "default"
}

function NativeSelect({
  className,
  size = "default",
  ...props
}: NativeSelectProps) {
  return (
    <div
      className={cn(
        "group/native-select relative w-fit",
        className
      )}
      data-slot="native-select-wrapper"
      data-size={size}
    >
      <select
        data-slot="native-select"
        data-size={size}
        className="h-(--control-h) min-h-(--hit-min) w-full min-w-0 appearance-none rounded-md border border-border-strong bg-surface-2 py-0.5 pr-6 pl-2 text-(length:--control-text) transition-[color,background-color,border-color] duration-100 select-none placeholder:text-muted-foreground hover:bg-surface-3 focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring disabled:pointer-events-none disabled:cursor-not-allowed disabled:border-border disabled:bg-transparent disabled:text-fg-disabled aria-invalid:border-destructive data-[size=sm]:h-6"
        {...props}
      />
      <ChevronDownIcon className="pointer-events-none absolute inset-y-0 right-1.5 my-auto size-3.5 text-muted-foreground select-none group-data-[size=sm]/native-select:size-3 group-has-[select:disabled]/native-select:text-fg-disabled" aria-hidden="true" data-slot="native-select-icon" />
    </div>
  )
}

function NativeSelectOption({
  className,
  ...props
}: React.ComponentProps<"option">) {
  return (
    <option
      data-slot="native-select-option"
      className={cn("bg-popover text-popover-foreground", className)}
      {...props}
    />
  )
}

function NativeSelectOptGroup({
  className,
  ...props
}: React.ComponentProps<"optgroup">) {
  return (
    <optgroup
      data-slot="native-select-optgroup"
      className={cn("bg-popover text-popover-foreground", className)}
      {...props}
    />
  )
}

export { NativeSelect, NativeSelectOptGroup, NativeSelectOption }
