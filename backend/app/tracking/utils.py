from math import sqrt


def bbox_center(box):

    x1,y1,x2,y2 = box

    return (

        (x1+x2)/2,

        (y1+y2)/2

    )


def euclidean(p1,p2):

    return sqrt(

        (p1[0]-p2[0])**2 +

        (p1[1]-p2[1])**2

    )