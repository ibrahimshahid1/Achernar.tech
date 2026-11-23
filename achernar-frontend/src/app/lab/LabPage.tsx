import { useState, type ReactNode } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import {
  Breadcrumb, BreadcrumbItem, BreadcrumbLink, BreadcrumbList, BreadcrumbPage, BreadcrumbSeparator,
} from "@/components/ui/breadcrumb";
import { Button } from "@/components/ui/button";
import { ButtonGroup } from "@/components/ui/button-group";
import { Checkbox } from "@/components/ui/checkbox";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList, CommandShortcut } from "@/components/ui/command";
import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from "@/components/ui/context-menu";
import {
  Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger,
} from "@/components/ui/dialog";
import { Drawer, DrawerContent, DrawerDescription, DrawerHeader, DrawerTitle, DrawerTrigger } from "@/components/ui/drawer";
import {
  DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel,
  DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupInput, InputGroupText } from "@/components/ui/input-group";
import { Item, ItemContent, ItemDescription, ItemTitle } from "@/components/ui/item";
import { Kbd, KbdGroup } from "@/components/ui/kbd";
import { Label } from "@/components/ui/label";
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import {
  Sidebar, SidebarContent, SidebarGroup, SidebarGroupLabel, SidebarMenu, SidebarMenuButton, SidebarMenuItem, SidebarProvider,
} from "@/components/ui/sidebar";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { Toggle } from "@/components/ui/toggle";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { labFixtures } from "@/components/instrument/lab-fixtures";

/*
 * Dev-only component lab (redesign plan M2, 9.1). Every primitive in its main
 * states, side by side in Graphite, Night and Daylight. Nested data-theme
 * subtrees re-resolve every token (theme.css maps them on :root, [data-theme]).
 * Overlays render in a portal under <body>, so they follow the page theme
 * chosen in the toolbar, not the column they were opened from.
 */

type Theme = "graphite" | "night" | "daylight";
const THEMES: Theme[] = ["graphite", "night", "daylight"];

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="border-b border-border py-3" data-lab-section={title}>
      <h2 className="mb-2 text-micro uppercase text-fg-secondary">{title}</h2>
      <div className="flex flex-wrap items-start gap-3">{children}</div>
    </section>
  );
}

function Primitives() {
  const [slider, setSlider] = useState([40]);
  // cmdk scrolls its selected item into view on mount, which drags the whole
  // page down when the inline Command starts off-screen. Start with no
  // selection; arrow keys still move the highlight.
  const [commandValue, setCommandValue] = useState("");
  return (
    <>
      <Section title="Button">
        {(["default", "outline", "secondary", "ghost", "destructive", "link"] as const).map((variant) => (
          <div key={variant} className="flex flex-col gap-1">
            <Button variant={variant}>{variant}</Button>
            <Button variant={variant} disabled>disabled</Button>
          </div>
        ))}
        <div className="flex flex-col gap-1">
          <Button size="sm">small</Button>
          <Button size="lg">large</Button>
        </div>
      </Section>

      <Section title="Input, Textarea, Label, Field">
        <div className="flex w-56 flex-col gap-1">
          <Label htmlFor="lab-in">Exposure (s)</Label>
          <Input id="lab-in" defaultValue="2.5" />
        </div>
        <Input className="w-40" placeholder="Placeholder" />
        <Input className="w-40" disabled defaultValue="Disabled" />
        <Input className="w-40" aria-invalid defaultValue="-3" />
        <Textarea className="w-56" defaultValue="Operator notes" />
        <Field className="w-56" data-invalid>
          <FieldLabel htmlFor="lab-field">Gain</FieldLabel>
          <Input id="lab-field" aria-invalid defaultValue="9000" />
          <FieldDescription>0 to 4000</FieldDescription>
          <FieldError errors={[{ message: "Gain must be 4000 or less." }]} />
        </Field>
      </Section>

      <Section title="InputGroup, ButtonGroup, Kbd">
        <InputGroup className="w-56">
          <InputGroupInput defaultValue="120" />
          <InputGroupAddon align="inline-end"><InputGroupText>s</InputGroupText></InputGroupAddon>
        </InputGroup>
        <ButtonGroup>
          <Button variant="outline">Fit</Button>
          <Button variant="outline">2×</Button>
          <Button variant="outline">4×</Button>
        </ButtonGroup>
        <KbdGroup><Kbd>Shift</Kbd><Kbd>N</Kbd></KbdGroup>
      </Section>

      <Section title="Checkbox, Switch, Slider, Toggle">
        <label className="flex items-center gap-2"><Checkbox /> Off</label>
        <label className="flex items-center gap-2"><Checkbox defaultChecked /> On</label>
        <label className="flex items-center gap-2"><Checkbox disabled /> Disabled</label>
        <label className="flex items-center gap-2"><Switch /> Off</label>
        <label className="flex items-center gap-2"><Switch defaultChecked /> On</label>
        <label className="flex items-center gap-2"><Switch disabled /> Disabled</label>
        <Slider className="w-40" value={slider} onValueChange={setSlider} max={100} step={1} aria-label="Lab slider" />
        <Toggle aria-label="Crosshair">Crosshair</Toggle>
        <Toggle aria-label="Clipping" defaultPressed>Clipping</Toggle>
        <ToggleGroup type="single" defaultValue="lin" variant="outline">
          <ToggleGroupItem value="lin">Lin</ToggleGroupItem>
          <ToggleGroupItem value="log">Log</ToggleGroupItem>
        </ToggleGroup>
      </Section>

      <Section title="Select, NativeSelect">
        <Select defaultValue="iso1600">
          <SelectTrigger className="w-40" aria-label="ISO"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value="iso800">ISO 800</SelectItem>
            <SelectItem value="iso1600">ISO 1600</SelectItem>
            <SelectItem value="iso3200">ISO 3200</SelectItem>
          </SelectContent>
        </Select>
        <NativeSelect className="w-40" aria-label="Binning" defaultValue="2">
          <NativeSelectOption value="1">bin 1</NativeSelectOption>
          <NativeSelectOption value="2">bin 2</NativeSelectOption>
        </NativeSelect>
      </Section>

      <Section title="Tabs">
        <Tabs defaultValue="camera" className="w-72">
          <TabsList>
            <TabsTrigger value="camera">Camera</TabsTrigger>
            <TabsTrigger value="capture">Capture</TabsTrigger>
            <TabsTrigger value="display" disabled>Display</TabsTrigger>
          </TabsList>
          <TabsContent value="camera">Camera settings</TabsContent>
          <TabsContent value="capture">Capture settings</TabsContent>
        </Tabs>
        <Tabs defaultValue="trends" className="w-72">
          <TabsList variant="line">
            <TabsTrigger value="timeline">Timeline</TabsTrigger>
            <TabsTrigger value="trends">Trends</TabsTrigger>
          </TabsList>
        </Tabs>
      </Section>

      <Section title="Table, ScrollArea, Separator">
        <Table className="w-72">
          <TableHeader>
            <TableRow><TableHead>Device</TableHead><TableHead className="text-right">Temp</TableHead></TableRow>
          </TableHeader>
          <TableBody>
            <TableRow><TableCell>Canon EOS R50</TableCell><TableCell className="text-right font-mono">—</TableCell></TableRow>
            <TableRow data-state="selected"><TableCell>Simulator camera</TableCell><TableCell className="text-right font-mono">−9.8 °C</TableCell></TableRow>
          </TableBody>
        </Table>
        <ScrollArea className="h-24 w-48 border border-border">
          <div className="p-2">{Array.from({ length: 12 }, (_, i) => <p key={i}>Log line {i + 1}</p>)}</div>
        </ScrollArea>
        <div className="flex h-16 items-center gap-2">Left<Separator orientation="vertical" />Right</div>
      </Section>

      <Section title="Alert, Empty, Item, Breadcrumb, Collapsible">
        <Alert className="w-72">
          <AlertTitle>Daemon reachable</AlertTitle>
          <AlertDescription>Status refreshed 2 s ago.</AlertDescription>
        </Alert>
        <Alert variant="destructive" className="w-72">
          <AlertTitle>Mount lost</AlertTitle>
          <AlertDescription>No readback for 12 s.</AlertDescription>
        </Alert>
        <Empty className="w-56 border border-border">
          <EmptyHeader>
            <EmptyTitle>No frames yet</EmptyTitle>
            <EmptyDescription>Start a preview to see frames.</EmptyDescription>
          </EmptyHeader>
        </Empty>
        <Item variant="outline" className="w-64">
          <ItemContent>
            <ItemTitle>Canon EOS R50</ItemTitle>
            <ItemDescription>gphoto2 · USB</ItemDescription>
          </ItemContent>
        </Item>
        <Breadcrumb>
          <BreadcrumbList>
            <BreadcrumbItem><BreadcrumbLink href="#lab">Equipment</BreadcrumbLink></BreadcrumbItem>
            <BreadcrumbSeparator />
            <BreadcrumbItem><BreadcrumbPage>Camera</BreadcrumbPage></BreadcrumbItem>
          </BreadcrumbList>
        </Breadcrumb>
        <Collapsible className="w-56">
          <CollapsibleTrigger asChild><Button variant="ghost" size="sm">Advanced</Button></CollapsibleTrigger>
          <CollapsibleContent className="pt-1 text-fg-secondary">Hidden details</CollapsibleContent>
        </Collapsible>
      </Section>

      <Section title="Command (inline), Resizable, Sidebar">
        <Command className="w-64 border border-border" value={commandValue} onValueChange={setCommandValue}>
          <CommandInput placeholder="Type a command" />
          <CommandList>
            <CommandEmpty>No results.</CommandEmpty>
            <CommandGroup heading="Camera">
              <CommandItem>Start preview<CommandShortcut>P</CommandShortcut></CommandItem>
              <CommandItem>Capture bundle</CommandItem>
            </CommandGroup>
          </CommandList>
        </Command>
        <ResizablePanelGroup orientation="horizontal" className="h-24 max-w-64 border border-border">
          <ResizablePanel defaultSize="50%"><div className="p-2">Viewer</div></ResizablePanel>
          <ResizableHandle withHandle />
          <ResizablePanel defaultSize="50%"><div className="p-2">Inspector</div></ResizablePanel>
        </ResizablePanelGroup>
        <div className="h-40 w-56 overflow-hidden border border-border">
          <SidebarProvider className="min-h-0">
            <Sidebar collapsible="none">
              <SidebarContent>
                <SidebarGroup>
                  <SidebarGroupLabel>Workspaces</SidebarGroupLabel>
                  <SidebarMenu>
                    <SidebarMenuItem><SidebarMenuButton isActive>Observe</SidebarMenuButton></SidebarMenuItem>
                    <SidebarMenuItem><SidebarMenuButton>Equipment</SidebarMenuButton></SidebarMenuItem>
                  </SidebarMenu>
                </SidebarGroup>
              </SidebarContent>
            </Sidebar>
          </SidebarProvider>
        </div>
      </Section>

      <Section title="Overlays (open from the trigger)">
        <Dialog>
          <DialogTrigger asChild><Button variant="outline">Dialog</Button></DialogTrigger>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Connect camera</DialogTitle>
              <DialogDescription>Choose a discovered device.</DialogDescription>
            </DialogHeader>
            <DialogFooter><DialogClose asChild><Button variant="outline">Close</Button></DialogClose></DialogFooter>
          </DialogContent>
        </Dialog>
        <AlertDialog>
          <AlertDialogTrigger asChild><Button variant="outline">Alert dialog</Button></AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Park the mount?</AlertDialogTitle>
              <AlertDialogDescription>Tracking stops until you unpark.</AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction>Park</AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
        <Sheet>
          <SheetTrigger asChild><Button variant="outline">Sheet</Button></SheetTrigger>
          <SheetContent>
            <SheetHeader><SheetTitle>Add device</SheetTitle><SheetDescription>Discover, select, connect.</SheetDescription></SheetHeader>
          </SheetContent>
        </Sheet>
        <Drawer>
          <DrawerTrigger asChild><Button variant="outline">Drawer</Button></DrawerTrigger>
          <DrawerContent>
            <DrawerHeader><DrawerTitle>Bottom panel</DrawerTitle><DrawerDescription>Phone and tablet layout.</DrawerDescription></DrawerHeader>
          </DrawerContent>
        </Drawer>
        <Popover>
          <PopoverTrigger asChild><Button variant="outline">Popover</Button></PopoverTrigger>
          <PopoverContent>Stretch settings</PopoverContent>
        </Popover>
        <DropdownMenu>
          <DropdownMenuTrigger asChild><Button variant="outline">Menu</Button></DropdownMenuTrigger>
          <DropdownMenuContent>
            <DropdownMenuLabel>View</DropdownMenuLabel>
            <DropdownMenuItem>Fit</DropdownMenuItem>
            <DropdownMenuCheckboxItem checked>Crosshair</DropdownMenuCheckboxItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem disabled>Export (needs a frame)</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
        <ContextMenu>
          <ContextMenuTrigger className="flex h-9 items-center border border-dashed border-border-strong px-3">Right-click here</ContextMenuTrigger>
          <ContextMenuContent><ContextMenuItem>Pin pixel</ContextMenuItem></ContextMenuContent>
        </ContextMenu>
        <Tooltip>
          <TooltipTrigger asChild><Button variant="outline">Tooltip</Button></TooltipTrigger>
          <TooltipContent>Repeats visible text only</TooltipContent>
        </Tooltip>
      </Section>
    </>
  );
}

function InstrumentKit() {
  const components = [...new Set(labFixtures.map((f) => f.component))];
  return (
    <>
      {components.map((component) => (
        <Section key={component} title={`Instrument · ${component}`}>
          {labFixtures.filter((f) => f.component === component).map((f) => (
            <figure key={f.id} className="flex min-w-0 flex-col gap-1" style={f.width ? { width: f.width, maxWidth: "100%" } : { width: "100%" }}
              data-lab-fixture={f.id}>
              {f.render()}
              <figcaption className="text-xs text-fg-tertiary">{f.state} · {f.note}</figcaption>
            </figure>
          ))}
        </Section>
      ))}
    </>
  );
}

export default function LabPage() {
  const [pageTheme, setPageTheme] = useState<Theme>(() => (document.documentElement.dataset.theme as Theme) ?? "graphite");
  const [columns, setColumns] = useState<Theme[]>(THEMES);

  const choosePageTheme = (theme: Theme) => {
    document.documentElement.dataset.theme = theme;
    setPageTheme(theme);
  };

  return (
    <TooltipProvider>
      <div className="min-h-dvh bg-background text-base text-fg">
        <header className="flex flex-wrap items-center gap-3 border-b border-border bg-surface-1 px-4 py-2">
          <h1 className="text-md font-semibold">Component lab</h1>
          <span className="text-fg-tertiary">Dev only. Fixture content, no hardware.</span>
          <label className="ml-auto flex items-center gap-2 text-fg-secondary">
            Page theme
            <NativeSelect aria-label="Page theme" value={pageTheme} onChange={(e) => choosePageTheme(e.target.value as Theme)}>
              {THEMES.map((t) => <NativeSelectOption key={t} value={t}>{t}</NativeSelectOption>)}
            </NativeSelect>
          </label>
          <label className="flex items-center gap-2 text-fg-secondary">
            Columns
            <NativeSelect aria-label="Columns" value={columns.length === 3 ? "all" : columns[0]}
              onChange={(e) => setColumns(e.target.value === "all" ? THEMES : [e.target.value as Theme])}>
              <NativeSelectOption value="all">all three</NativeSelectOption>
              {THEMES.map((t) => <NativeSelectOption key={t} value={t}>{t}</NativeSelectOption>)}
            </NativeSelect>
          </label>
        </header>
        <div className="grid gap-px bg-border" style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0, 1fr))` }}>
          {columns.map((theme) => (
            <div key={theme} data-theme={theme} data-lab-column={theme} className="min-w-0 bg-background px-4 text-fg">
              <p className="border-b border-border py-2 text-micro uppercase text-fg-tertiary">{theme}</p>
              <Primitives />
              <InstrumentKit />
            </div>
          ))}
        </div>
      </div>
    </TooltipProvider>
  );
}
