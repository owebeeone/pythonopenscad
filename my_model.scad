color(c="darkseagreen") {
  translate(v=[0.0, 0.0, 4.5]) {
    linear_extrude(height=3.0, twist=45.0, slices=16, scale=[2.5, 0.5]) {
      translate(v=[0.0, 0.0, 0.0]) {
        square(size=[1.0, 1.0]);
      }
    }
  }
}

