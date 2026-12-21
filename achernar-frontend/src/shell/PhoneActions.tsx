import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { SheetClose } from "@/components/ui/sheet";
import { unacknowledgedCount } from "@/lib/alerts";
import { DocumentFullscreen } from "./DocumentFullscreen";
import { ThemeChoice } from "./ThemeControls";
import { resetNightDimmer, useShellUi } from "./shellUi";
import { useAlertState } from "./useAlertState";

export default function PhoneActions() {
  const { state, now } = useAlertState();
  const count = unacknowledgedCount(state, now);
  return (
    <div className="grid gap-2 px-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
      <SheetClose asChild>
        <Button variant="outline" onClick={() => useShellUi.getState().open("palette")}>
          Command palette
        </Button>
      </SheetClose>
      <SheetClose asChild>
        <Button variant="outline" onClick={() => useShellUi.getState().open("alerts")}>
          {count ? `Alerts (${count} awaiting acknowledgement)` : "Alerts"}
        </Button>
      </SheetClose>
      <ThemeChoice />
      <Button variant="outline" onClick={resetNightDimmer}>
        Reset Night dimmer
      </Button>
      <DocumentFullscreen />
      <SheetClose asChild>
        <Button variant="outline" asChild>
          <Link to="/settings">Settings</Link>
        </Button>
      </SheetClose>
      <SheetClose asChild>
        <Button variant="outline" onClick={() => useShellUi.getState().open("help")}>
          Keyboard shortcuts
        </Button>
      </SheetClose>
    </div>
  );
}
