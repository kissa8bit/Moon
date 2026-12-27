# Graphics Manager

This modul host all graphics instances inherited from `graphicsInterface`, that throw results of render by linkers (inherited from `linkable`) in common `graphicsLinker` container, each graphics can set own linking shader that makes render in common window, which determines whether the image will overlap the others, will be mixed (also depends on the settings of the linker pipeline) or will be discarded. The instances are layers of the window: each one linked by `setGraphics` is drawn over those linked before. `setGraphics` and `layer` return the `Layer` of an instance, which moves it (`above`, `below`, `toTop`, `toBottom`) or hides and shows it without losing its place:

```cpp
app.setGraphics(&game);
app.setGraphics(&panel);
app.setGraphics(&preview).above(&game).hide();
...
app.layer(&preview).show();
```

The manager owns the device: it is made before the instances and destroyed after them. An instance leaves the manager by itself when it is destroyed, or by `removeGraphics` / `detach`. 