# Graphics Manager

This modul host all graphics instances inherited from `GraphicsInterface`. A frame is made in two steps: every instance does its own work out of the window (`prepare`), then all of them draw the results in one common pass into the window, `WindowPass` (`drawInWindow`). Each graphics draws there by its own pipeline, which determines whether the image will overlap the others, will be mixed or will be discarded. The instances are layers of the window: each one linked by `setGraphics` is drawn over those linked before. `setGraphics` and `layer` return the `Layer` of an instance, which moves it (`above`, `below`, `toTop`, `toBottom`) or hides and shows it without losing its place:

```cpp
app.setGraphics(&game);
app.setGraphics(&panel);
app.setGraphics(&preview).above(&game).hide();
...
app.layer(&preview).show();
```

The manager owns the device: it is made before the instances and destroyed after them. An instance leaves the manager by itself when it is destroyed, or by `removeGraphics` / `detach`. 