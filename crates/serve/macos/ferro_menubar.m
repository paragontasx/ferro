#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <stdatomic.h>
#import <stdbool.h>

typedef char *(*FerroSnapshotFn)(void *ctx);
typedef char *(*FerroActionFn)(void *ctx, const char *action_json);
typedef void (*FerroFreeStrFn)(char *ptr);

@class FerroMenuController;
static FerroMenuController *g_controller = nil;
static _Atomic bool g_stopping = false;

static NSString *FerroStringOrEmpty(id val) {
    if ([val isKindOfClass:[NSString class]]) {
        return (NSString *)val;
    }
    return @"";
}

static NSString *FerroOptionalString(id val) {
    if ([val isKindOfClass:[NSString class]]) {
        NSString *s = (NSString *)val;
        return s.length > 0 ? s : nil;
    }
    return nil;
}

static BOOL FerroBool(id val) {
    if ([val isKindOfClass:[NSNumber class]]) {
        return [(NSNumber *)val boolValue];
    }
    return NO;
}

static uint64_t FerroU64(id val) {
    if ([val isKindOfClass:[NSNumber class]]) {
        return [(NSNumber *)val unsignedLongLongValue];
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Ferro vector menu bar mark (3-piece chevron polygon, W/H = 1.1884)
// ---------------------------------------------------------------------------

static NSImage *FerroMakeStatusIcon(NSString *phase) {
    NSSize size = NSMakeSize(18.0, 18.0);
    NSImage *image = [NSImage imageWithSize:size
                                    flipped:NO
                             drawingHandler:^BOOL(NSRect dstRect) {
        (void)dstRect;
        CGContextRef ctx = NSGraphicsContext.currentContext.CGContext;
        if (!ctx) {
            return NO;
        }

        NSColor *ferroOrange = [NSColor colorWithSRGBRed:224.0 / 255.0
                                                   green:83.0 / 255.0
                                                    blue:9.0 / 255.0
                                                   alpha:1.0];
        NSColor *markColor = ferroOrange;
        NSColor *dotColor = nil;

        if ([phase isEqualToString:@"ready"]) {
            markColor = ferroOrange;
            dotColor = nil;
        } else if ([phase isEqualToString:@"loading"]) {
            markColor = [ferroOrange colorWithAlphaComponent:0.55];
            dotColor = NSColor.systemGrayColor;
        } else if ([phase isEqualToString:@"paused"]) {
            markColor = [NSColor.labelColor colorWithAlphaComponent:0.38];
            dotColor = nil;
        } else if ([phase isEqualToString:@"pausing"]) {
            markColor = [NSColor.labelColor colorWithAlphaComponent:0.45];
            dotColor = NSColor.systemGrayColor;
        } else {
            // stopping or error
            markColor = NSColor.labelColor;
            dotColor = NSColor.systemRedColor;
        }

        static const CGFloat topChevron[][2] = {
            {0.236, 0.000}, {1.000, 0.000}, {0.815, 0.207},
            {0.246, 0.207}, {0.000, 0.478}, {0.000, 0.262},
        };
        static const CGFloat midChevron[][2] = {
            {0.275, 0.306}, {0.826, 0.306}, {0.652, 0.503},
            {0.298, 0.503}, {0.179, 0.638}, {0.179, 0.742},
            {0.000, 0.936}, {0.000, 0.610},
        };
        static const CGFloat botTri[][2] = {
            {0.302, 0.609}, {0.587, 0.609}, {0.225, 1.000}, {0.225, 0.701},
        };

        const CGFloat drawW = 16.0;
        const CGFloat drawH = 16.0 / 1.1884;
        const CGFloat ox = 1.0;
        const CGFloat oy = (18.0 - drawH) / 2.0;

        CGMutablePathRef path = CGPathCreateMutable();

        #define FERRO_ADD_POLY(ARR, COUNT) do { \
            for (size_t i = 0; i < (COUNT); i++) { \
                CGPoint p = CGPointMake(ox + (ARR)[i][0] * drawW, oy + (1.0 - (ARR)[i][1]) * drawH); \
                if (i == 0) CGPathMoveToPoint(path, NULL, p.x, p.y); \
                else CGPathAddLineToPoint(path, NULL, p.x, p.y); \
            } \
            CGPathCloseSubpath(path); \
        } while (0)

        FERRO_ADD_POLY(topChevron, sizeof(topChevron) / sizeof(topChevron[0]));
        FERRO_ADD_POLY(midChevron, sizeof(midChevron) / sizeof(midChevron[0]));
        FERRO_ADD_POLY(botTri, sizeof(botTri) / sizeof(botTri[0]));

        #undef FERRO_ADD_POLY

        CGContextSaveGState(ctx);
        CGContextSetFillColorWithColor(ctx, markColor.CGColor);
        CGContextAddPath(ctx, path);
        CGContextFillPath(ctx);
        CGContextRestoreGState(ctx);
        CGPathRelease(path);

        if (dotColor) {
            const CGFloat dotX = 14.6;
            const CGFloat dotY = 3.6;
            const CGFloat dotR = 2.1;
            CGContextSaveGState(ctx);
            CGContextSetFillColorWithColor(ctx, dotColor.CGColor);
            CGContextFillEllipseInRect(ctx, CGRectMake(dotX - dotR, dotY - dotR, dotR * 2.0, dotR * 2.0));
            CGContextRestoreGState(ctx);
        }

        return YES;
    }];
    image.template = NO;
    return image;
}

// ---------------------------------------------------------------------------
// Live RAM preview delegate for Configure Launch modal
// ---------------------------------------------------------------------------

@interface FerroLaunchDialogDelegate : NSObject <NSTextFieldDelegate>
@property(nonatomic, weak) FerroMenuController *owner;
@property(nonatomic, strong) NSTextField *slotsField;
@property(nonatomic, strong) NSTextField *ctxField;
@property(nonatomic, strong) NSTextField *memField;
@property(nonatomic, strong) NSTextField *estLabel;
@property(nonatomic, copy, nullable) NSString *pendingModelPath;
@property(nonatomic, copy, nullable) NSString *pendingPlePath;
- (void)updateEstimate;
@end

// ---------------------------------------------------------------------------
// Main menu bar controller
// ---------------------------------------------------------------------------

@interface FerroMenuController : NSObject <NSApplicationDelegate, NSMenuDelegate>
@property(nonatomic, assign) void *rustCtx;
@property(nonatomic, assign) FerroSnapshotFn snapshotFn;
@property(nonatomic, assign) FerroActionFn actionFn;
@property(nonatomic, assign) FerroFreeStrFn freeStrFn;

@property(nonatomic, strong) NSStatusItem *statusItem;
@property(nonatomic, strong) NSMenu *menu;
@property(nonatomic, strong) NSTimer *pollTimer;

@property(nonatomic, strong) NSMenuItem *headerItem;
@property(nonatomic, strong) NSMenuItem *loadedModelItem;
@property(nonatomic, strong) NSMenuItem *detail1Item;
@property(nonatomic, strong) NSMenuItem *detail2Item;
@property(nonatomic, strong) NSMenuItem *errorItem;

@property(nonatomic, strong) NSMenuItem *primaryActionItem;
@property(nonatomic, strong) NSMenuItem *reloadItem;

@property(nonatomic, strong) NSMenuItem *modelMenuItem;
@property(nonatomic, strong) NSMenu *modelSubmenu;
@property(nonatomic, strong) NSMutableArray<NSMenuItem *> *modelDynamicItems;

@property(nonatomic, strong) NSMenuItem *slotsItem;
@property(nonatomic, strong) NSMenu *slotsSubmenu;
@property(nonatomic, strong) NSMutableArray<NSMenuItem *> *slotsPresetItems;
@property(nonatomic, strong) NSMenuItem *slotsCustomCurrentItem;
@property(nonatomic, strong) NSMenuItem *slotsCustomActionItem;

@property(nonatomic, strong) NSMenuItem *ctxItem;
@property(nonatomic, strong) NSMenu *ctxSubmenu;
@property(nonatomic, strong) NSMutableArray<NSMenuItem *> *ctxPresetItems;
@property(nonatomic, strong) NSMenuItem *ctxCustomCurrentItem;
@property(nonatomic, strong) NSMenuItem *ctxCustomActionItem;

@property(nonatomic, strong) NSMenuItem *optionsItem;
@property(nonatomic, strong) NSMenu *optionsSubmenu;
@property(nonatomic, strong) NSMutableArray<NSMenuItem *> *optionsDynamicItems;

@property(nonatomic, strong) NSMenuItem *configureItem;
@property(nonatomic, strong) NSMenuItem *estRamItem;

@property(nonatomic, strong) NSMenuItem *dashboardItem;
@property(nonatomic, strong) NSMenuItem *logsFolderItem;
@property(nonatomic, strong) NSMenuItem *quitItem;

@property(nonatomic, strong, nullable) NSDictionary *lastSnapshot;
@property(nonatomic, assign) uint64_t builtCatalogRev;
@property(nonatomic, copy, nullable) NSString *builtOptionsSignature;
@property(nonatomic, assign) BOOL isMenuOpen;

- (nullable NSDictionary *)sendAction:(NSDictionary *)payload;
- (void)refreshFromRust;
- (void)shutdownUI;
@end

@implementation FerroLaunchDialogDelegate

- (void)controlTextDidChange:(NSNotification *)obj {
    (void)obj;
    [self updateEstimate];
}

- (void)updateEstimate {
    NSMutableDictionary *req = [NSMutableDictionary dictionaryWithDictionary:@{
        @"action": @"estimate_ram",
        @"slots_str": self.slotsField.stringValue ?: @"",
        @"ctx_str": self.ctxField.stringValue ?: @"",
        @"mem_str": self.memField.stringValue ?: @"",
    }];
    if (self.pendingModelPath.length > 0) {
        req[@"model_path"] = self.pendingModelPath;
    }
    if (self.pendingPlePath.length > 0) {
        req[@"ple_path"] = self.pendingPlePath;
    }
    NSDictionary *reply = [self.owner sendAction:req];
    NSString *line = FerroOptionalString(reply[@"line"]) ?: @"Est. RAM: —";
    BOOL exceeds = FerroBool(reply[@"exceeds_budget"]);
    self.estLabel.stringValue = line;
    self.estLabel.textColor = exceeds ? NSColor.systemRedColor : NSColor.secondaryLabelColor;
}

@end

@implementation FerroMenuController

- (instancetype)initWithCtx:(void *)ctx
                 snapshotFn:(FerroSnapshotFn)snapshotFn
                   actionFn:(FerroActionFn)actionFn
                  freeStrFn:(FerroFreeStrFn)freeStrFn {
    self = [super init];
    if (self) {
        _rustCtx = ctx;
        _snapshotFn = snapshotFn;
        _actionFn = actionFn;
        _freeStrFn = freeStrFn;
        _menu = [[NSMenu alloc] init];
        _modelSubmenu = [[NSMenu alloc] init];
        _modelDynamicItems = [NSMutableArray array];
        _slotsSubmenu = [[NSMenu alloc] init];
        _slotsPresetItems = [NSMutableArray array];
        _ctxSubmenu = [[NSMenu alloc] init];
        _ctxPresetItems = [NSMutableArray array];
        _optionsSubmenu = [[NSMenu alloc] init];
        _optionsDynamicItems = [NSMutableArray array];
        _builtCatalogRev = 0;
        _isMenuOpen = NO;
    }
    return self;
}

- (nullable NSDictionary *)fetchSnapshot {
    if (atomic_load(&g_stopping) || !self.snapshotFn) {
        return nil;
    }
    char *raw = self.snapshotFn(self.rustCtx);
    if (!raw) {
        return nil;
    }
    NSData *data = [NSData dataWithBytes:raw length:strlen(raw)];
    self.freeStrFn(raw);
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    return [obj isKindOfClass:[NSDictionary class]] ? (NSDictionary *)obj : nil;
}

- (nullable NSDictionary *)sendAction:(NSDictionary *)payload {
    if (atomic_load(&g_stopping) || !self.actionFn) {
        return nil;
    }
    NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
    if (!jsonData) {
        return nil;
    }
    NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
    char *raw = self.actionFn(self.rustCtx, jsonStr.UTF8String);
    if (!raw) {
        return nil;
    }
    NSData *replyData = [NSData dataWithBytes:raw length:strlen(raw)];
    self.freeStrFn(raw);
    id obj = [NSJSONSerialization JSONObjectWithData:replyData options:0 error:nil];
    return [obj isKindOfClass:[NSDictionary class]] ? (NSDictionary *)obj : nil;
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    self.statusItem = [[NSStatusBar systemStatusBar] statusItemWithLength:NSSquareStatusItemLength];
    self.statusItem.button.imagePosition = NSImageOnly;

    [self setupMenu];
    self.statusItem.menu = self.menu;

    [self refreshFromRust];
    [self scheduleTimerWithInterval:3.0];
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    (void)sender;
    if (atomic_load(&g_stopping)) {
        return NSTerminateNow;
    }
    [self sendAction:@{@"action": @"quit"}];
    return NSTerminateCancel;
}

- (void)shutdownUI {
    [self.pollTimer invalidate];
    self.pollTimer = nil;
    if (self.statusItem) {
        [[NSStatusBar systemStatusBar] removeStatusItem:self.statusItem];
        self.statusItem = nil;
    }
    if (NSApp.modalWindow != nil) {
        [NSApp abortModal];
    }
    [NSApp stop:nil];
    NSEvent *wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                       location:NSZeroPoint
                                  modifierFlags:0
                                      timestamp:0
                                   windowNumber:0
                                        context:nil
                                        subtype:0
                                          data1:0
                                          data2:0];
    if (wake) {
        [NSApp postEvent:wake atStart:YES];
    }
}

- (void)scheduleTimerWithInterval:(NSTimeInterval)interval {
    [self.pollTimer invalidate];
    __weak FerroMenuController *weakSelf = self;
    self.pollTimer = [NSTimer timerWithTimeInterval:interval
                                            repeats:YES
                                              block:^(NSTimer *timer) {
        (void)timer;
        [weakSelf refreshFromRust];
    }];
    [[NSRunLoop mainRunLoop] addTimer:self.pollTimer forMode:NSRunLoopCommonModes];
}

- (void)menuWillOpen:(NSMenu *)menu {
    if (menu != self.menu) {
        return;
    }
    self.isMenuOpen = YES;
    [self sendAction:@{@"action": @"refresh_catalog"}];
    [self refreshFromRustForceRebuildSubmenus:YES];
    [self scheduleTimerWithInterval:1.0];
}

- (void)menuDidClose:(NSMenu *)menu {
    if (menu != self.menu) {
        return;
    }
    self.isMenuOpen = NO;
    [self scheduleTimerWithInterval:3.0];
}

- (void)setupMenu {
    self.menu.autoenablesItems = NO;
    self.menu.delegate = self;

    self.headerItem = [[NSMenuItem alloc] initWithTitle:@"Ferro — Loading…" action:nil keyEquivalent:@""];
    self.loadedModelItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    self.detail1Item = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    self.detail2Item = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    self.errorItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];

    for (NSMenuItem *item in @[self.headerItem, self.loadedModelItem, self.detail1Item, self.detail2Item, self.errorItem]) {
        item.enabled = NO;
        [self.menu addItem:item];
    }
    [self.menu addItem:[NSMenuItem separatorItem]];

    self.primaryActionItem = [[NSMenuItem alloc] initWithTitle:@"Pause (Free RAM)" action:@selector(handlePause:) keyEquivalent:@""];
    self.primaryActionItem.target = self;
    [self.menu addItem:self.primaryActionItem];

    self.reloadItem = [[NSMenuItem alloc] initWithTitle:@"Reload Model" action:@selector(handleReload:) keyEquivalent:@""];
    self.reloadItem.target = self;
    [self.menu addItem:self.reloadItem];

    [self.menu addItem:[NSMenuItem separatorItem]];

    self.modelSubmenu.autoenablesItems = NO;
    self.modelMenuItem = [[NSMenuItem alloc] initWithTitle:@"Model" action:nil keyEquivalent:@""];
    self.modelMenuItem.submenu = self.modelSubmenu;
    [self.menu addItem:self.modelMenuItem];

    self.slotsSubmenu.autoenablesItems = NO;
    NSArray<NSNumber *> *slotPresets = @[@1, @2, @4, @6, @8];
    for (NSNumber *preset in slotPresets) {
        NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:[NSString stringWithFormat:@"%@", preset]
                                                      action:@selector(handleSelectSlotsPreset:)
                                               keyEquivalent:@""];
        item.target = self;
        item.representedObject = preset;
        [self.slotsSubmenu addItem:item];
        [self.slotsPresetItems addObject:item];
    }
    self.slotsCustomCurrentItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    self.slotsCustomCurrentItem.enabled = NO;
    self.slotsCustomCurrentItem.state = NSControlStateValueOn;
    self.slotsCustomCurrentItem.hidden = YES;
    [self.slotsSubmenu addItem:self.slotsCustomCurrentItem];
    [self.slotsSubmenu addItem:[NSMenuItem separatorItem]];
    self.slotsCustomActionItem = [[NSMenuItem alloc] initWithTitle:@"Custom…" action:@selector(handleConfigureLaunch:) keyEquivalent:@""];
    self.slotsCustomActionItem.target = self;
    [self.slotsSubmenu addItem:self.slotsCustomActionItem];
    self.slotsItem = [[NSMenuItem alloc] initWithTitle:@"Slots" action:nil keyEquivalent:@""];
    self.slotsItem.submenu = self.slotsSubmenu;
    [self.menu addItem:self.slotsItem];

    self.ctxSubmenu.autoenablesItems = NO;
    NSArray<NSArray *> *ctxPresets = @[
        @[@32768ULL, @"32K (32,768)"],
        @[@65536ULL, @"64K (65,536)"],
        @[@131072ULL, @"128K (131,072)"],
        @[@262144ULL, @"256K (262,144)"],
        @[@524288ULL, @"512K (524,288)"],
        @[@1048576ULL, @"1M (1,048,576)"],
    ];
    for (NSArray *pair in ctxPresets) {
        NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:(NSString *)pair[1]
                                                      action:@selector(handleSelectCtxPreset:)
                                               keyEquivalent:@""];
        item.target = self;
        item.representedObject = pair[0];
        [self.ctxSubmenu addItem:item];
        [self.ctxPresetItems addObject:item];
    }
    self.ctxCustomCurrentItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    self.ctxCustomCurrentItem.enabled = NO;
    self.ctxCustomCurrentItem.state = NSControlStateValueOn;
    self.ctxCustomCurrentItem.hidden = YES;
    [self.ctxSubmenu addItem:self.ctxCustomCurrentItem];
    [self.ctxSubmenu addItem:[NSMenuItem separatorItem]];
    self.ctxCustomActionItem = [[NSMenuItem alloc] initWithTitle:@"Custom…" action:@selector(handleConfigureLaunch:) keyEquivalent:@""];
    self.ctxCustomActionItem.target = self;
    [self.ctxSubmenu addItem:self.ctxCustomActionItem];
    self.ctxItem = [[NSMenuItem alloc] initWithTitle:@"Context / Slot" action:nil keyEquivalent:@""];
    self.ctxItem.submenu = self.ctxSubmenu;
    [self.menu addItem:self.ctxItem];

    self.optionsSubmenu.autoenablesItems = NO;
    self.optionsItem = [[NSMenuItem alloc] initWithTitle:@"Options" action:nil keyEquivalent:@""];
    self.optionsItem.submenu = self.optionsSubmenu;
    [self.menu addItem:self.optionsItem];

    self.configureItem = [[NSMenuItem alloc] initWithTitle:@"Configure Launch…" action:@selector(handleConfigureLaunch:) keyEquivalent:@""];
    self.configureItem.target = self;
    [self.menu addItem:self.configureItem];

    self.estRamItem = [[NSMenuItem alloc] initWithTitle:@"Est. RAM: —" action:nil keyEquivalent:@""];
    self.estRamItem.enabled = NO;
    [self.menu addItem:self.estRamItem];

    [self.menu addItem:[NSMenuItem separatorItem]];

    self.dashboardItem = [[NSMenuItem alloc] initWithTitle:@"Open Dashboard" action:@selector(handleOpenDashboard:) keyEquivalent:@""];
    self.dashboardItem.target = self;
    [self.menu addItem:self.dashboardItem];

    self.logsFolderItem = [[NSMenuItem alloc] initWithTitle:@"Open Logs Folder" action:@selector(handleOpenLogsFolder:) keyEquivalent:@""];
    self.logsFolderItem.target = self;
    [self.menu addItem:self.logsFolderItem];

    [self.menu addItem:[NSMenuItem separatorItem]];

    self.quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit Ferro" action:@selector(handleQuit:) keyEquivalent:@""];
    self.quitItem.target = self;
    [self.menu addItem:self.quitItem];
}

- (void)setTitle:(NSMenuItem *)item title:(NSString *)title {
    if (![item.title isEqualToString:title]) {
        item.title = title;
    }
}

- (void)setHidden:(NSMenuItem *)item hidden:(BOOL)hidden {
    if (item.hidden != hidden) {
        item.hidden = hidden;
    }
}

- (void)setEnabled:(NSMenuItem *)item enabled:(BOOL)enabled {
    if (item.enabled != enabled) {
        item.enabled = enabled;
    }
}

- (void)setState:(NSMenuItem *)item state:(NSControlStateValue)state {
    if (item.state != state) {
        item.state = state;
    }
}

- (void)refreshFromRust {
    [self refreshFromRustForceRebuildSubmenus:NO];
}

- (void)refreshFromRustForceRebuildSubmenus:(BOOL)forceRebuild {
    NSDictionary *snap = [self fetchSnapshot];
    if (!snap) {
        return;
    }
    self.lastSnapshot = snap;

    NSString *phase = FerroStringOrEmpty(snap[@"phase"]);
    NSString *tooltip = FerroStringOrEmpty(snap[@"tooltip"]);
    if (self.statusItem.button) {
        self.statusItem.button.image = FerroMakeStatusIcon(phase);
        self.statusItem.button.toolTip = tooltip;
    }

    BOOL busy = FerroBool(snap[@"busy"]);
    BOOL editable = !busy;

    [self setTitle:self.headerItem title:FerroStringOrEmpty(snap[@"header"])];

    BOOL showLoaded = FerroBool(snap[@"show_loaded_model"]);
    NSString *loadedModel = FerroStringOrEmpty(snap[@"loaded_model"]);
    [self setTitle:self.loadedModelItem title:[NSString stringWithFormat:@"Loaded: %@", loadedModel]];
    [self setHidden:self.loadedModelItem hidden:!showLoaded];

    [self setTitle:self.detail1Item title:FerroStringOrEmpty(snap[@"detail1"])];
    [self setHidden:self.detail1Item hidden:NO];

    NSString *detail2 = FerroOptionalString(snap[@"detail2"]);
    if (detail2) {
        [self setTitle:self.detail2Item title:detail2];
        [self setHidden:self.detail2Item hidden:NO];
    } else {
        [self setHidden:self.detail2Item hidden:YES];
    }

    NSString *err = FerroOptionalString(snap[@"error"]);
    if (err) {
        NSString *shortErr = err.length > 72 ? [[err substringToIndex:69] stringByAppendingString:@"…"] : err;
        [self setTitle:self.errorItem title:[NSString stringWithFormat:@"Error: %@", shortErr]];
        [self setHidden:self.errorItem hidden:NO];
    } else {
        [self setHidden:self.errorItem hidden:YES];
    }

    if ([phase isEqualToString:@"paused"] || [phase isEqualToString:@"error"]) {
        [self setTitle:self.primaryActionItem title:@"Start / Resume"];
        self.primaryActionItem.action = @selector(handleResume:);
        [self setEnabled:self.primaryActionItem enabled:YES];
    } else if ([phase isEqualToString:@"ready"] || [phase isEqualToString:@"loading"]) {
        [self setTitle:self.primaryActionItem title:@"Pause (Free RAM)"];
        self.primaryActionItem.action = @selector(handlePause:);
        [self setEnabled:self.primaryActionItem enabled:!busy];
    } else if ([phase isEqualToString:@"pausing"]) {
        [self setTitle:self.primaryActionItem title:@"Pausing…"];
        self.primaryActionItem.action = nil;
        [self setEnabled:self.primaryActionItem enabled:NO];
    } else {
        [self setTitle:self.primaryActionItem title:@"Stopping…"];
        self.primaryActionItem.action = nil;
        [self setEnabled:self.primaryActionItem enabled:NO];
    }

    [self setTitle:self.reloadItem title:FerroStringOrEmpty(snap[@"restart_title"])];
    [self setEnabled:self.reloadItem enabled:FerroBool(snap[@"can_reload"])];

    NSDictionary *staged = [snap[@"staged"] isKindOfClass:[NSDictionary class]] ? snap[@"staged"] : @{};
    NSString *stagedModelId = FerroStringOrEmpty(staged[@"model_id"]);
    uint64_t stagedSlots = FerroU64(staged[@"slots"]);
    uint64_t stagedCtx = FerroU64(staged[@"ctx_size"]);
    NSString *stagedCtxLabel = FerroStringOrEmpty(staged[@"ctx_label"]);
    NSString *stagedCtxExact = FerroStringOrEmpty(staged[@"ctx_exact"]);

    [self setTitle:self.modelMenuItem title:[NSString stringWithFormat:@"Model: %@", stagedModelId]];
    [self setEnabled:self.modelMenuItem enabled:editable];

    uint64_t rev = FerroU64(snap[@"catalog_rev"]);
    NSString *optSig = [NSString stringWithFormat:@"%@|%@|%@|%@|%d|%d|%llu",
                        FerroStringOrEmpty(staged[@"family"]),
                        FerroStringOrEmpty(staged[@"kv_dtype"]),
                        FerroStringOrEmpty(staged[@"ple_mode"]),
                        FerroStringOrEmpty(staged[@"ple_path"]),
                        FerroBool(staged[@"no_drafter"]),
                        FerroBool(staged[@"needs_external_ple"]),
                        rev];

    if (forceRebuild || (!self.isMenuOpen && rev != self.builtCatalogRev)) {
        [self rebuildModelSubmenuFromSnapshot:snap];
        self.builtCatalogRev = rev;
    }
    if (forceRebuild || (!self.isMenuOpen && ![optSig isEqualToString:self.builtOptionsSignature ?: @""])) {
        [self rebuildOptionsSubmenuFromSnapshot:snap];
        self.builtOptionsSignature = optSig;
    }

    for (NSMenuItem *item in self.modelDynamicItems) {
        [self setEnabled:item enabled:editable];
    }
    for (NSMenuItem *item in self.optionsDynamicItems) {
        [self setEnabled:item enabled:editable];
    }

    [self setTitle:self.slotsItem title:[NSString stringWithFormat:@"Slots: %llu", stagedSlots]];
    [self setEnabled:self.slotsItem enabled:editable];
    BOOL matchedSlotPreset = NO;
    for (NSMenuItem *item in self.slotsPresetItems) {
        uint64_t presetVal = [(NSNumber *)item.representedObject unsignedLongLongValue];
        BOOL match = (presetVal == stagedSlots);
        if (match) matchedSlotPreset = YES;
        [self setEnabled:item enabled:editable];
        [self setState:item state:match ? NSControlStateValueOn : NSControlStateValueOff];
    }
    if (!matchedSlotPreset && stagedSlots > 0) {
        [self setTitle:self.slotsCustomCurrentItem title:[NSString stringWithFormat:@"%llu (custom)", stagedSlots]];
        [self setHidden:self.slotsCustomCurrentItem hidden:NO];
    } else {
        [self setHidden:self.slotsCustomCurrentItem hidden:YES];
    }
    [self setEnabled:self.slotsCustomActionItem enabled:editable];

    [self setTitle:self.ctxItem title:[NSString stringWithFormat:@"Context / Slot: %@", stagedCtxLabel]];
    [self setEnabled:self.ctxItem enabled:editable];
    BOOL matchedCtxPreset = NO;
    for (NSMenuItem *item in self.ctxPresetItems) {
        uint64_t presetVal = [(NSNumber *)item.representedObject unsignedLongLongValue];
        BOOL match = (presetVal == stagedCtx);
        if (match) matchedCtxPreset = YES;
        [self setEnabled:item enabled:editable];
        [self setState:item state:match ? NSControlStateValueOn : NSControlStateValueOff];
    }
    if (!matchedCtxPreset && stagedCtx > 0) {
        [self setTitle:self.ctxCustomCurrentItem
                 title:[NSString stringWithFormat:@"%@ (%@) — custom", stagedCtxLabel, stagedCtxExact]];
        [self setHidden:self.ctxCustomCurrentItem hidden:NO];
    } else {
        [self setHidden:self.ctxCustomCurrentItem hidden:YES];
    }
    [self setEnabled:self.ctxCustomActionItem enabled:editable];

    [self setTitle:self.optionsItem title:FerroStringOrEmpty(staged[@"options_summary"])];
    [self setEnabled:self.optionsItem enabled:editable];

    [self setEnabled:self.configureItem enabled:editable];
    [self setTitle:self.estRamItem title:FerroStringOrEmpty(staged[@"est_ram_line"])];

    [self setEnabled:self.dashboardItem enabled:FerroBool(snap[@"dashboard_reachable"])];
    NSString *logsDir = FerroOptionalString(snap[@"logs_dir"]);
    [self setHidden:self.logsFolderItem hidden:(logsDir == nil)];
    [self setEnabled:self.logsFolderItem enabled:(logsDir != nil)];
    [self setEnabled:self.quitItem enabled:YES];
}

- (void)rebuildModelSubmenuFromSnapshot:(NSDictionary *)snap {
    [self.modelSubmenu removeAllItems];
    [self.modelDynamicItems removeAllObjects];

    NSArray *models = [snap[@"models"] isKindOfClass:[NSArray class]] ? snap[@"models"] : @[];
    NSArray<NSString *> *families = @[@"qwen4", @"inkling2"];
    BOOL addedAny = NO;

    for (NSString *fam in families) {
        NSMutableArray<NSDictionary *> *group = [NSMutableArray array];
        NSString *famDisplay = fam;
        for (id entry in models) {
            if (![entry isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary *m = (NSDictionary *)entry;
            if ([FerroStringOrEmpty(m[@"family"]) isEqualToString:fam]) {
                [group addObject:m];
                famDisplay = FerroStringOrEmpty(m[@"family_name"]);
            }
        }
        if (group.count == 0) continue;

        if (addedAny) {
            [self.modelSubmenu addItem:[NSMenuItem separatorItem]];
        }
        addedAny = YES;

        NSMenuItem *hdr = [[NSMenuItem alloc] initWithTitle:famDisplay action:nil keyEquivalent:@""];
        hdr.enabled = NO;
        [self.modelSubmenu addItem:hdr];

        for (NSDictionary *m in group) {
            NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:FerroStringOrEmpty(m[@"title"])
                                                          action:@selector(handleSelectModel:)
                                                   keyEquivalent:@""];
            item.target = self;
            item.representedObject = FerroStringOrEmpty(m[@"path"]);
            item.state = FerroBool(m[@"selected"]) ? NSControlStateValueOn : NSControlStateValueOff;
            [self.modelSubmenu addItem:item];
            [self.modelDynamicItems addObject:item];
        }
    }

    if (!addedAny) {
        NSMenuItem *empty = [[NSMenuItem alloc] initWithTitle:@"No packs found in ~/hive-exl3-data/packs"
                                                       action:nil
                                                keyEquivalent:@""];
        empty.enabled = NO;
        [self.modelSubmenu addItem:empty];
    }

    [self.modelSubmenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *chooseItem = [[NSMenuItem alloc] initWithTitle:@"Choose Model Folder…"
                                                        action:@selector(handleChooseModelFolder:)
                                                 keyEquivalent:@""];
    chooseItem.target = self;
    [self.modelSubmenu addItem:chooseItem];
    [self.modelDynamicItems addObject:chooseItem];

    NSMenuItem *hint = [[NSMenuItem alloc] initWithTitle:@"Hold ⌥ Option to Stage Without Loading"
                                                  action:nil
                                           keyEquivalent:@""];
    hint.enabled = NO;
    [self.modelSubmenu addItem:hint];
}

- (void)rebuildOptionsSubmenuFromSnapshot:(NSDictionary *)snap {
    [self.optionsSubmenu removeAllItems];
    [self.optionsDynamicItems removeAllObjects];

    NSDictionary *staged = [snap[@"staged"] isKindOfClass:[NSDictionary class]] ? snap[@"staged"] : @{};
    NSString *family = FerroStringOrEmpty(staged[@"family"]);
    BOOL noDrafter = FerroBool(staged[@"no_drafter"]);
    BOOL hasAnyDrafter = FerroBool(staged[@"has_any_drafter"]);
    NSString *drafterLabel = FerroStringOrEmpty(staged[@"drafter_label"]);

    NSMenuItem *drafterItem = [[NSMenuItem alloc] initWithTitle:[NSString stringWithFormat:@"DFlash2 Drafter (%@)", drafterLabel]
                                                         action:@selector(handleToggleDrafter:)
                                                  keyEquivalent:@""];
    drafterItem.target = self;
    drafterItem.state = (!noDrafter && hasAnyDrafter) ? NSControlStateValueOn : NSControlStateValueOff;
    if (!hasAnyDrafter && !noDrafter) {
        drafterItem.enabled = NO;
    } else {
        [self.optionsDynamicItems addObject:drafterItem];
    }
    [self.optionsSubmenu addItem:drafterItem];

    [self.optionsSubmenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *kvHdr = [[NSMenuItem alloc] initWithTitle:@"KV Cache Precision" action:nil keyEquivalent:@""];
    kvHdr.enabled = NO;
    [self.optionsSubmenu addItem:kvHdr];

    NSArray<NSArray<NSString *> *> *kvChoices = [family isEqualToString:@"qwen4"]
        ? @[@[@"q8", @"Q8 (recommended)"], @[@"f16", @"FP16"]]
        : @[@[@"q8", @"Q8"], @[@"bf16", @"BF16"], @[@"f16", @"FP16"], @[@"f32", @"FP32"]];
    NSString *activeKv = FerroStringOrEmpty(staged[@"kv_dtype"]);
    if ([activeKv isEqualToString:@"fp16"]) activeKv = @"f16";

    for (NSArray<NSString *> *pair in kvChoices) {
        NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:pair[1]
                                                      action:@selector(handleSelectKvDtype:)
                                               keyEquivalent:@""];
        item.target = self;
        item.representedObject = pair[0];
        item.state = [activeKv isEqualToString:pair[0]] ? NSControlStateValueOn : NSControlStateValueOff;
        [self.optionsSubmenu addItem:item];
        [self.optionsDynamicItems addObject:item];
    }

    if ([family isEqualToString:@"qwen4"]) {
        [self.optionsSubmenu addItem:[NSMenuItem separatorItem]];
        NSMenuItem *pleHdr = [[NSMenuItem alloc] initWithTitle:@"Qwen4 PLE Table" action:nil keyEquivalent:@""];
        pleHdr.enabled = NO;
        [self.optionsSubmenu addItem:pleHdr];

        NSString *pleMode = FerroStringOrEmpty(staged[@"ple_mode"]);
        NSMenuItem *mmapItem = [[NSMenuItem alloc] initWithTitle:@"PLE Mode: Mmap (0 GiB wired)"
                                                          action:@selector(handleSelectPleMode:)
                                                   keyEquivalent:@""];
        mmapItem.target = self;
        mmapItem.representedObject = @"mmap";
        mmapItem.state = ![pleMode isEqualToString:@"resident"] ? NSControlStateValueOn : NSControlStateValueOff;
        [self.optionsSubmenu addItem:mmapItem];
        [self.optionsDynamicItems addObject:mmapItem];

        NSMenuItem *resItem = [[NSMenuItem alloc] initWithTitle:@"PLE Mode: Resident (wired in RAM)"
                                                         action:@selector(handleSelectPleMode:)
                                                  keyEquivalent:@""];
        resItem.target = self;
        resItem.representedObject = @"resident";
        resItem.state = [pleMode isEqualToString:@"resident"] ? NSControlStateValueOn : NSControlStateValueOff;
        [self.optionsSubmenu addItem:resItem];
        [self.optionsDynamicItems addObject:resItem];

        BOOL needsExternalPle = FerroBool(staged[@"needs_external_ple"]);
        NSString *activePlePath = FerroOptionalString(staged[@"ple_path"]);
        NSArray *pleTables = [snap[@"ple_tables"] isKindOfClass:[NSArray class]] ? snap[@"ple_tables"] : @[];

        if (!needsExternalPle) {
            NSMenuItem *bundled = [[NSMenuItem alloc] initWithTitle:@"Table: Bundled in Pack"
                                                             action:@selector(handleSelectPleTable:)
                                                      keyEquivalent:@""];
            bundled.target = self;
            bundled.representedObject = @"";
            bundled.state = (activePlePath == nil) ? NSControlStateValueOn : NSControlStateValueOff;
            [self.optionsSubmenu addItem:bundled];
            [self.optionsDynamicItems addObject:bundled];
        }

        for (id entry in pleTables) {
            if (![entry isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary *t = (NSDictionary *)entry;
            NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:FerroStringOrEmpty(t[@"title"])
                                                          action:@selector(handleSelectPleTable:)
                                                   keyEquivalent:@""];
            item.target = self;
            item.representedObject = FerroStringOrEmpty(t[@"path"]);
            item.state = FerroBool(t[@"selected"]) ? NSControlStateValueOn : NSControlStateValueOff;
            [self.optionsSubmenu addItem:item];
            [self.optionsDynamicItems addObject:item];
        }

        NSMenuItem *choosePle = [[NSMenuItem alloc] initWithTitle:@"Choose PLE File…"
                                                           action:@selector(handleChoosePleFile:)
                                                    keyEquivalent:@""];
        choosePle.target = self;
        [self.optionsSubmenu addItem:choosePle];
        [self.optionsDynamicItems addObject:choosePle];
    }
}

// ---------------------------------------------------------------------------
// Menu actions
// ---------------------------------------------------------------------------

- (void)handlePause:(id)sender {
    (void)sender;
    [self sendAction:@{@"action": @"pause"}];
    [self refreshFromRust];
}

- (void)handleResume:(id)sender {
    (void)sender;
    [self sendAction:@{@"action": @"resume"}];
    [self refreshFromRust];
}

- (void)handleReload:(id)sender {
    (void)sender;
    [self sendAction:@{@"action": @"restart"}];
    [self refreshFromRust];
}

- (void)handleQuit:(id)sender {
    (void)sender;
    [self sendAction:@{@"action": @"quit"}];
    [self refreshFromRust];
}

- (void)handleSelectSlotsPreset:(NSMenuItem *)sender {
    NSNumber *num = [sender.representedObject isKindOfClass:[NSNumber class]] ? sender.representedObject : nil;
    if (!num) return;
    [self sendAction:@{@"action": @"set_slots", @"slots": num}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleSelectCtxPreset:(NSMenuItem *)sender {
    NSNumber *num = [sender.representedObject isKindOfClass:[NSNumber class]] ? sender.representedObject : nil;
    if (!num) return;
    [self sendAction:@{@"action": @"set_ctx", @"ctx_size": num}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleToggleDrafter:(id)sender {
    (void)sender;
    [self sendAction:@{@"action": @"toggle_drafter"}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleSelectKvDtype:(NSMenuItem *)sender {
    NSString *kv = FerroOptionalString(sender.representedObject);
    if (!kv) return;
    [self sendAction:@{@"action": @"set_kv_dtype", @"kv_dtype": kv}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleSelectPleMode:(NSMenuItem *)sender {
    NSString *mode = FerroOptionalString(sender.representedObject);
    if (!mode) return;
    [self sendAction:@{@"action": @"set_ple_mode", @"ple_mode": mode}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleSelectPleTable:(NSMenuItem *)sender {
    NSString *path = FerroStringOrEmpty(sender.representedObject);
    [self sendAction:@{@"action": @"set_ple_path", @"path": path}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (nullable NSString *)promptForPleFileForModel:(NSString *)modelId {
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.title = @"Choose Qwen4 PLE Table";
    panel.message = [NSString stringWithFormat:@"%@ needs an external lossless PLE table (e.g. ple_ngram_bf16.safetensors or ple_ngram_q8.safetensors).", modelId];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = NO;
    panel.allowsMultipleSelection = NO;
    NSString *packsDir = FerroOptionalString(self.lastSnapshot[@"default_packs_dir"]);
    if (packsDir) {
        panel.directoryURL = [NSURL fileURLWithPath:packsDir isDirectory:YES];
    }
    UTType *stType = [UTType typeWithFilenameExtension:@"safetensors"];
    if (stType) {
        panel.allowedContentTypes = @[stType];
    }
    [NSApp activateIgnoringOtherApps:YES];
    return ([panel runModal] == NSModalResponseOK) ? panel.URL.path : nil;
}

- (void)handleChoosePleFile:(id)sender {
    (void)sender;
    NSDictionary *staged = self.lastSnapshot[@"staged"];
    NSString *modelId = FerroOptionalString(staged[@"model_id"]) ?: @"Qwen4";
    NSString *chosen = [self promptForPleFileForModel:modelId];
    if (!chosen) return;
    [self sendAction:@{@"action": @"set_ple_path", @"path": chosen}];
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleSelectModel:(NSMenuItem *)sender {
    NSString *path = FerroOptionalString(sender.representedObject);
    if (!path) return;
    BOOL stageOnly = (NSApp.currentEvent.modifierFlags & NSEventModifierFlagOption) != 0;
    [self performModelSelectionAtPath:path stageOnly:stageOnly explicitPle:nil];
}

- (void)handleChooseModelFolder:(id)sender {
    (void)sender;
    BOOL stageOnly = (NSApp.currentEvent.modifierFlags & NSEventModifierFlagOption) != 0;

    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.title = @"Choose Model Pack Folder";
    panel.message = @"Select an Inkling 2 or Qwen4 pack directory containing config.json and .safetensors weights.";
    panel.canChooseFiles = NO;
    panel.canChooseDirectories = YES;
    panel.allowsMultipleSelection = NO;
    NSString *packsDir = FerroOptionalString(self.lastSnapshot[@"default_packs_dir"]);
    if (packsDir) {
        panel.directoryURL = [NSURL fileURLWithPath:packsDir isDirectory:YES];
    }
    [NSApp activateIgnoringOtherApps:YES];
    if ([panel runModal] != NSModalResponseOK || !panel.URL.path) {
        return;
    }

    NSDictionary *inspectReply = [self sendAction:@{
        @"action": @"inspect_model_folder",
        @"path": panel.URL.path,
    }];
    if (!FerroBool(inspectReply[@"ok"])) {
        [self showWarningTitle:@"Unsupported Model Folder"
                       message:FerroOptionalString(inspectReply[@"error"]) ?: @"Folder is not a valid Inkling 2 or Qwen4 pack."];
        return;
    }

    [self performModelSelectionAtPath:panel.URL.path stageOnly:stageOnly explicitPle:nil];
}

- (void)performModelSelectionAtPath:(NSString *)path
                          stageOnly:(BOOL)stageOnly
                        explicitPle:(nullable NSString *)explicitPle {
    NSMutableDictionary *req = [NSMutableDictionary dictionaryWithDictionary:@{
        @"action": @"select_model",
        @"path": path,
        @"stage_only": @(stageOnly),
    }];
    if (explicitPle.length > 0) {
        req[@"ple_path"] = explicitPle;
    }
    NSDictionary *reply = [self sendAction:req];
    if (!reply) {
        return;
    }

    if (FerroBool(reply[@"ok"])) {
        [self refreshFromRustForceRebuildSubmenus:YES];
        return;
    }

    NSString *missingPleModel = FerroOptionalString(reply[@"needs_ple_file"]);
    if (missingPleModel && explicitPle == nil) {
        NSString *chosenPle = [self promptForPleFileForModel:missingPleModel];
        if (chosenPle) {
            [self performModelSelectionAtPath:path stageOnly:stageOnly explicitPle:chosenPle];
        }
        return;
    }

    NSDictionary *budgetInfo = [reply[@"needs_confirm_budget"] isKindOfClass:[NSDictionary class]]
        ? (NSDictionary *)reply[@"needs_confirm_budget"]
        : nil;
    if (budgetInfo) {
        NSString *modelId = FerroStringOrEmpty(budgetInfo[@"model_id"]);
        NSString *estGib = FerroStringOrEmpty(budgetInfo[@"est_gib"]);
        NSString *budgetGib = FerroStringOrEmpty(budgetInfo[@"budget_gib"]);
        uint64_t slots = FerroU64(budgetInfo[@"slots"]);
        NSString *ctxLabel = FerroStringOrEmpty(budgetInfo[@"ctx_label"]);

        NSAlert *alert = [[NSAlert alloc] init];
        alert.alertStyle = NSAlertStyleWarning;
        alert.messageText = [NSString stringWithFormat:@"Load %@?", modelId];
        alert.informativeText = [NSString stringWithFormat:
            @"Estimated RAM (~%@) exceeds the current %@ budget at %llu slots × %@ context.",
            estGib, budgetGib, slots, ctxLabel];
        [alert addButtonWithTitle:@"Configure & Load…"];
        [alert addButtonWithTitle:@"Stage Without Loading"];
        [alert addButtonWithTitle:@"Cancel"];

        [NSApp activateIgnoringOtherApps:YES];
        NSModalResponse resp = [alert runModal];
        if (resp == NSAlertFirstButtonReturn) {
            [self presentLaunchConfigDialogForModelId:modelId
                                     pendingModelPath:FerroOptionalString(budgetInfo[@"model_path"])
                                       pendingPlePath:FerroOptionalString(budgetInfo[@"ple_path"])];
        } else if (resp == NSAlertSecondButtonReturn) {
            [self performModelSelectionAtPath:path stageOnly:YES explicitPle:explicitPle];
        }
        return;
    }

    NSString *err = FerroOptionalString(reply[@"error"]);
    if (err) {
        [self showWarningTitle:@"Cannot Select Model" message:err];
    }
}

- (void)handleConfigureLaunch:(id)sender {
    (void)sender;
    NSDictionary *snap = [self fetchSnapshot];
    if (snap) {
        self.lastSnapshot = snap;
    }
    NSDictionary *staged = self.lastSnapshot[@"staged"];
    NSString *modelId = FerroOptionalString(staged[@"model_id"]) ?: @"Ferro";
    [self presentLaunchConfigDialogForModelId:modelId pendingModelPath:nil pendingPlePath:nil];
}

- (void)presentLaunchConfigDialogForModelId:(NSString *)modelId
                           pendingModelPath:(nullable NSString *)pendingModelPath
                             pendingPlePath:(nullable NSString *)pendingPlePath {
    NSDictionary *snap = self.lastSnapshot ?: [self fetchSnapshot] ?: @{};
    NSDictionary *staged = [snap[@"staged"] isKindOfClass:[NSDictionary class]] ? snap[@"staged"] : @{};
    NSString *phase = FerroStringOrEmpty(snap[@"phase"]);

    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleInformational;
    alert.messageText = [NSString stringWithFormat:@"Launch Configuration — %@", modelId];
    alert.informativeText = @"Changes apply immediately on reload/start inside this running Ferro instance.";

    NSView *container = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 300, 186)];

    NSTextField *slotsLabel = [NSTextField labelWithString:@"Slots (1–64)"];
    slotsLabel.frame = NSMakeRect(0, 164, 300, 18);
    [container addSubview:slotsLabel];

    NSTextField *slotsField = [NSTextField textFieldWithString:[NSString stringWithFormat:@"%llu", MAX(FerroU64(staged[@"slots"]), 1ULL)]];
    slotsField.frame = NSMakeRect(0, 136, 300, 24);
    slotsField.placeholderString = @"2";
    [container addSubview:slotsField];

    NSTextField *ctxLabel = [NSTextField labelWithString:@"Context per slot (e.g. 128K, 256K, 1M)"];
    ctxLabel.frame = NSMakeRect(0, 110, 300, 18);
    [container addSubview:ctxLabel];

    NSTextField *ctxField = [NSTextField textFieldWithString:FerroOptionalString(staged[@"ctx_label"]) ?: @"128K"];
    ctxField.frame = NSMakeRect(0, 82, 300, 24);
    ctxField.placeholderString = @"256K";
    [container addSubview:ctxField];

    NSTextField *memLabel = [NSTextField labelWithString:@"Max RAM budget in GB (e.g. 72GB, 96GB; blank = unlimited)"];
    memLabel.frame = NSMakeRect(0, 56, 300, 18);
    [container addSubview:memLabel];

    id rawBudgetGB = staged[@"max_resident_mem_gb"];
    NSString *memInit = ([rawBudgetGB isKindOfClass:[NSNumber class]] && [(NSNumber *)rawBudgetGB unsignedLongLongValue] > 0)
        ? [NSString stringWithFormat:@"%@GB", rawBudgetGB]
        : @"";
    NSTextField *memField = [NSTextField textFieldWithString:memInit];
    memField.frame = NSMakeRect(0, 28, 300, 24);
    memField.placeholderString = @"72GB";
    [container addSubview:memField];

    NSTextField *estLabel = [NSTextField labelWithString:@""];
    estLabel.frame = NSMakeRect(0, 4, 300, 18);
    estLabel.font = [NSFont systemFontOfSize:[NSFont smallSystemFontSize]];
    [container addSubview:estLabel];

    FerroLaunchDialogDelegate *dlg = [[FerroLaunchDialogDelegate alloc] init];
    dlg.owner = self;
    dlg.slotsField = slotsField;
    dlg.ctxField = ctxField;
    dlg.memField = memField;
    dlg.estLabel = estLabel;
    dlg.pendingModelPath = pendingModelPath;
    dlg.pendingPlePath = pendingPlePath;

    slotsField.delegate = dlg;
    ctxField.delegate = dlg;
    memField.delegate = dlg;
    [dlg updateEstimate];

    alert.accessoryView = container;
    alert.window.initialFirstResponder = slotsField;

    BOOL isPaused = [phase isEqualToString:@"paused"] || [phase isEqualToString:@"error"];
    NSString *firstMode = isPaused ? @"start" : @"restart";
    [alert addButtonWithTitle:isPaused ? @"Save & Start" : @"Save & Reload"];
    [alert addButtonWithTitle:@"Stage"];
    [alert addButtonWithTitle:@"Cancel"];

    [NSApp activateIgnoringOtherApps:YES];
    NSModalResponse response = [alert runModal];
    (void)dlg;

    NSString *chosenMode = nil;
    if (response == NSAlertFirstButtonReturn) {
        chosenMode = firstMode;
    } else if (response == NSAlertSecondButtonReturn) {
        chosenMode = @"save";
    } else {
        return;
    }

    NSMutableDictionary *req = [NSMutableDictionary dictionaryWithDictionary:@{
        @"action": @"configure_launch",
        @"slots_str": slotsField.stringValue ?: @"",
        @"ctx_str": ctxField.stringValue ?: @"",
        @"mem_str": memField.stringValue ?: @"",
        @"mode": chosenMode,
    }];
    if (pendingModelPath.length > 0) {
        req[@"model_path"] = pendingModelPath;
    }
    if (pendingPlePath.length > 0) {
        req[@"ple_path"] = pendingPlePath;
    }

    NSDictionary *reply = [self sendAction:req];
    if (!FerroBool(reply[@"ok"])) {
        [self showWarningTitle:@"Invalid Launch Configuration"
                       message:FerroOptionalString(reply[@"error"]) ?: @"Invalid settings."];
        return;
    }
    [self refreshFromRustForceRebuildSubmenus:YES];
}

- (void)handleOpenDashboard:(id)sender {
    (void)sender;
    NSString *urlStr = FerroOptionalString(self.lastSnapshot[@"dashboard_url"]);
    if (!urlStr) return;
    NSURL *url = [NSURL URLWithString:urlStr];
    if (url) {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
}

- (void)handleOpenLogsFolder:(id)sender {
    (void)sender;
    NSString *dir = FerroOptionalString(self.lastSnapshot[@"logs_dir"]);
    if (!dir) return;
    [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:dir isDirectory:YES]];
}

- (void)showWarningTitle:(NSString *)title message:(NSString *)message {
    NSAlert *warn = [[NSAlert alloc] init];
    warn.alertStyle = NSAlertStyleWarning;
    warn.messageText = title;
    warn.informativeText = message;
    [warn addButtonWithTitle:@"OK"];
    [NSApp activateIgnoringOtherApps:YES];
    [warn runModal];
}

@end

// ---------------------------------------------------------------------------
// C ABI entry points called from Rust (`crates/serve/src/menubar.rs`)
// ---------------------------------------------------------------------------

bool ferro_menubar_has_gui_session(void) {
    @autoreleasepool {
        CFDictionaryRef dict = CGSessionCopyCurrentDictionary();
        if (!dict) {
            return false;
        }
        CFBooleanRef loginDone = (CFBooleanRef)CFDictionaryGetValue(dict, kCGSessionLoginDoneKey);
        bool ok = (loginDone == kCFBooleanTrue);
        CFRelease(dict);
        return ok;
    }
}

void ferro_menubar_run(
    void *ctx,
    FerroSnapshotFn snapshot_fn,
    FerroActionFn action_fn,
    FerroFreeStrFn free_str_fn
) {
    @autoreleasepool {
        atomic_store(&g_stopping, false);
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];

        FerroMenuController *ctrl = [[FerroMenuController alloc] initWithCtx:ctx
                                                                  snapshotFn:snapshot_fn
                                                                    actionFn:action_fn
                                                                   freeStrFn:free_str_fn];
        g_controller = ctrl;
        app.delegate = ctrl;
        [app run];

        app.delegate = nil;
        g_controller = nil;
    }
}

void ferro_menubar_notify(void) {
    if (atomic_load(&g_stopping)) {
        return;
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!atomic_load(&g_stopping) && g_controller != nil) {
            [g_controller refreshFromRust];
        }
    });
}

void ferro_menubar_stop(void) {
    atomic_store(&g_stopping, true);
    dispatch_async(dispatch_get_main_queue(), ^{
        if (g_controller != nil) {
            [g_controller shutdownUI];
        }
    });
}
